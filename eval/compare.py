"""Compare Laya (local), Jev (TypeSafe) and a Claude model on a labeled classification task.

Usage (from the laya-mcp project):
    uv run --with httpx --with anthropic eval/compare.py --task task.json --data data.jsonl \
        [--sides laya,jev,claude] [--laya-profile NAME]

task.json:  {"instructions": "...", "criteria": {"label": "description", ...}}
data.jsonl: one {"text": "...", "label": "..."} per line; label must be a criteria key.

Env: TYPESAFE_API_KEY for jev, ANTHROPIC_API_KEY for claude. Laya needs nothing.
Laya's `confidence` column is its calibrated p_top (with --laya-profile) or raw top probability.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path


JEV_URL = "https://api.typesafe.ai/v1/systemone"


# ---------------------------------------------------------------- model calls

async def ask_laya(engine, task: dict, text: str, profile) -> dict:
    q = {"answer": {"type": "choice", "instructions": task["instructions"], "criteria": task["criteria"]}}
    res = await asyncio.to_thread(engine.predict, text, q, profile)
    a = res["answers"]["answer"]
    return {"pred": a["decision"], "confidence": a["p_top"], "top_prob": None,
            "latency_s": res["latency_ms"] / 1000, "input_tokens": res["state_tokens"],
            "output_tokens": 0, "model": f"laya-{res['checkpoint']}", "truncated": res["truncated"]}


async def ask_jev(client, task: dict, text: str, model: str) -> dict:
    body = {
        "state": text,
        "model": model,
        "questions": {
            "answer": {
                "type": "choice",
                "instructions": task["instructions"],
                "criteria": task["criteria"],
            }
        },
    }
    t0 = time.perf_counter()
    r = await client.post(JEV_URL, json=body)
    latency = time.perf_counter() - t0
    r.raise_for_status()
    data = r.json()
    ans = data["answers"]["answer"]
    probs = ans.get("probabilities") or {}
    return {
        "pred": ans["choice"],
        "confidence": ans.get("confidence"),
        "top_prob": max(probs.values()) if probs else None,
        "probabilities": probs,
        "latency_s": latency,
        "input_tokens": data.get("usage", {}).get("input_tokens", 0),
        "output_tokens": data.get("usage", {}).get("output_tokens", 0),
        "model": data.get("model"),
    }


async def ask_claude(client, task: dict, text: str, model: str) -> dict:
    labels = list(task["criteria"])
    options = "\n".join(
        f"- {k}: {v}" if v else f"- {k}" for k, v in task["criteria"].items()
    )
    tool = {
        "name": "answer",
        "description": "Record the selected option and your confidence.",
        "input_schema": {
            "type": "object",
            "properties": {
                "label": {"type": "string", "enum": labels},
                "confidence": {
                    "type": "number",
                    "description": "Probability (0-1) that the selected label is correct.",
                },
            },
            "required": ["label", "confidence"],
        },
    }
    prompt = (
        f"{task['instructions']}\n\nOptions:\n{options}\n\n"
        f"<input>\n{text}\n</input>\n\nPick exactly one option."
    )
    t0 = time.perf_counter()
    msg = await client.messages.create(
        model=model,
        max_tokens=200,
        tools=[tool],
        tool_choice={"type": "tool", "name": "answer"},
        messages=[{"role": "user", "content": prompt}],
    )
    latency = time.perf_counter() - t0
    out = next(b.input for b in msg.content if b.type == "tool_use")
    return {
        "pred": out["label"],
        "confidence": float(out["confidence"]),
        "top_prob": None,
        "latency_s": latency,
        "input_tokens": msg.usage.input_tokens,
        "output_tokens": msg.usage.output_tokens,
        "model": msg.model,
    }


async def run_side(name, fn, rows, concurrency):
    sem = asyncio.Semaphore(concurrency)
    done = 0

    async def one(i, row):
        nonlocal done
        async with sem:
            for attempt in range(4):
                try:
                    res = await fn(row["text"])
                    break
                except Exception as e:  # retry transient errors, then record failure
                    if attempt == 3:
                        res = {"error": f"{type(e).__name__}: {e}"}
                    else:
                        await asyncio.sleep(2 ** attempt)
            done += 1
            print(f"\r  {name}: {done}/{len(rows)}", end="", file=sys.stderr)
            return {"id": i, "label": row["label"], **res}

    results = await asyncio.gather(*(one(i, r) for i, r in enumerate(rows)))
    print(file=sys.stderr)
    return results


# ---------------------------------------------------------------- metrics

def calibration(results, conf_key="confidence", bins=5):
    """Expected calibration error + per-bin (mean confidence, accuracy, n)."""
    pts = [(r[conf_key], r["pred"] == r["label"]) for r in results if r.get(conf_key) is not None]
    if not pts:
        return None, []
    table, ece = [], 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        sel = [(c, ok) for c, ok in pts if lo <= c < hi or (b == bins - 1 and c == 1.0)]
        if not sel:
            continue
        mc = statistics.mean(c for c, _ in sel)
        acc = sum(ok for _, ok in sel) / len(sel)
        ece += len(sel) / len(pts) * abs(mc - acc)
        table.append({"bin": f"{lo:.1f}-{hi:.1f}", "mean_conf": mc, "accuracy": acc, "n": len(sel)})
    return ece, table


def coverage_at(results, thresholds, conf_key="confidence"):
    """For each threshold: share of items auto-handled and accuracy on those."""
    out = []
    for t in thresholds:
        sel = [r for r in results if r.get(conf_key) is not None and r[conf_key] >= t]
        acc = sum(r["pred"] == r["label"] for r in sel) / len(sel) if sel else None
        out.append({"threshold": t, "coverage": len(sel) / len(results), "accuracy": acc})
    return out


def macro_f1(results, labels):
    f1s = []
    for lab in labels:
        tp = sum(r["pred"] == lab and r["label"] == lab for r in results)
        fp = sum(r["pred"] == lab and r["label"] != lab for r in results)
        fn = sum(r["pred"] != lab and r["label"] == lab for r in results)
        if tp + fp + fn == 0:
            continue
        p = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * rc / (p + rc) if p + rc else 0.0)
    return statistics.mean(f1s) if f1s else 0.0


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def summarize(results, labels, price_in, price_out):
    ok = [r for r in results if "error" not in r]
    lat = [r["latency_s"] for r in ok]
    tin = sum(r["input_tokens"] for r in ok)
    tout = sum(r["output_tokens"] for r in ok)
    ece, bins = calibration(ok)
    s = {
        "n": len(results),
        "errors": len(results) - len(ok),
        "accuracy": sum(r["pred"] == r["label"] for r in ok) / len(ok) if ok else None,
        "macro_f1": macro_f1(ok, labels) if ok else None,
        "latency_p50_s": pct(lat, 0.5),
        "latency_p95_s": pct(lat, 0.95),
        "input_tokens": tin,
        "output_tokens": tout,
        "cost_usd": (tin * price_in + tout * price_out) / 1e6
        if price_in is not None and price_out is not None else None,
        "ece": ece,
        "calibration_bins": bins,
        "coverage": coverage_at(ok, [0.5, 0.7, 0.8, 0.9, 0.95]),
    }
    if ok and ok[0].get("top_prob") is not None:
        s["ece_top_prob"], s["calibration_bins_top_prob"] = calibration(ok, "top_prob")
    return s


def fmt(x, spec=".3f"):
    return "—" if x is None else format(x, spec)


def print_report(summaries, agreement):
    names = list(summaries)
    rows = [
        ("accuracy", "accuracy", ".1%"),
        ("macro F1", "macro_f1", ".3f"),
        ("errors", "errors", "d"),
        ("latency p50 (s)", "latency_p50_s", ".2f"),
        ("latency p95 (s)", "latency_p95_s", ".2f"),
        ("input tokens", "input_tokens", ",d"),
        ("output tokens", "output_tokens", ",d"),
        ("cost (USD)", "cost_usd", ".4f"),
        ("ECE (lower=better)", "ece", ".3f"),
    ]
    print("\n" + f"{'metric':<22}" + "".join(f"{n:>18}" for n in names))
    for label, key, spec in rows:
        print(f"{label:<22}" + "".join(f"{fmt(summaries[n][key], spec):>18}" for n in names))
    for pair, value in (agreement or {}).items():
        print(f"\n{pair} agreement: {value:.1%}")

    for n in names:
        s = summaries[n]
        print(f"\n[{n}] calibration — does confidence match reality?")
        print(f"  {'conf bin':<10}{'mean conf':>10}{'accuracy':>10}{'n':>6}")
        for b in s["calibration_bins"]:
            print(f"  {b['bin']:<10}{b['mean_conf']:>10.2f}{b['accuracy']:>10.1%}{b['n']:>6}")
        print(f"[{n}] act only when confidence ≥ t:")
        for c in s["coverage"]:
            print(f"  t={c['threshold']:<5} auto-handled {c['coverage']:>6.1%}   accuracy {fmt(c['accuracy'], '.1%'):>6}")


# ---------------------------------------------------------------- main

async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--jev-model", default="jev-latest")
    ap.add_argument("--claude-model", default="claude-haiku-4-5")
    ap.add_argument("--sides", default="laya", help="comma list of laya,jev,claude")
    ap.add_argument("--laya-profile", help="calibration profile to apply (default: raw probabilities)")
    ap.add_argument("--laya-checkpoint", default=None, choices=["multilingual", "english"])
    ap.add_argument("--limit", type=int, help="evaluate only the first N rows")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("eval_out"))
    # Prices in USD per million tokens. Jev input default is from typesafe.ai ($42 / 1B).
    ap.add_argument("--jev-price-in", type=float, default=0.042)
    ap.add_argument("--jev-price-out", type=float, default=0.0)  # output tokens are free
    ap.add_argument("--claude-price-in", type=float, default=None)
    ap.add_argument("--claude-price-out", type=float, default=None)
    args = ap.parse_args()

    task = json.loads(args.task.read_text())
    labels = list(task["criteria"])
    rows = [json.loads(l) for l in args.data.read_text().splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    bad = {r["label"] for r in rows} - set(labels)
    if bad:
        sys.exit(f"labels in data not in task criteria: {sorted(bad)}")

    sides = [s.strip() for s in args.sides.split(",") if s.strip()]
    unknown = set(sides) - {"laya", "jev", "claude"}
    if unknown:
        sys.exit(f"unknown sides: {sorted(unknown)}")
    need = {"jev": "TYPESAFE_API_KEY", "claude": "ANTHROPIC_API_KEY"}
    sides_needing_keys = [s for s in sides if s in need]
    missing = [need[s] for s in sides_needing_keys if not os.environ.get(need[s])]
    if missing:
        sys.exit(f"missing env vars: {', '.join(missing)} (or drop those --sides)")

    print(f"{len(rows)} examples, {len(labels)} labels: {labels}", file=sys.stderr)
    results, summaries = {}, {}

    if "laya" in sides:
        from laya_mcp import core
        engine = core.Engine(args.laya_checkpoint)
        profile = core.load_profile(args.laya_profile) if args.laya_profile else None
        await asyncio.to_thread(engine.agent)  # load once before timing
        results["laya"] = await run_side(
            "laya", lambda t: ask_laya(engine, task, t, profile), rows, 1)
        summaries["laya"] = summarize(results["laya"], labels, 0.0, 0.0)

    if "jev" in sides:
        import httpx
        headers = {"Authorization": f"Bearer {os.environ['TYPESAFE_API_KEY']}"}
        async with httpx.AsyncClient(headers=headers, timeout=60) as c:
            results["jev"] = await run_side(
                "jev", lambda t: ask_jev(c, task, t, args.jev_model), rows, args.concurrency)
        summaries["jev"] = summarize(results["jev"], labels, args.jev_price_in, args.jev_price_out)

    if "claude" in sides:
        from anthropic import AsyncAnthropic
        c = AsyncAnthropic()
        results["claude"] = await run_side(
            "claude", lambda t: ask_claude(c, task, t, args.claude_model), rows, args.concurrency)
        summaries["claude"] = summarize(results["claude"], labels, args.claude_price_in, args.claude_price_out)

    agreement = {}
    names = list(results)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            pairs = [(a, b) for a, b in zip(results[x], results[y]) if "error" not in a and "error" not in b]
            if pairs:
                agreement[f"{x}/{y}"] = sum(a["pred"] == b["pred"] for a, b in pairs) / len(pairs)

    args.out.mkdir(exist_ok=True)
    for name, res in results.items():
        with open(args.out / f"{name}_results.jsonl", "w") as f:
            for r, row in zip(res, rows):
                f.write(json.dumps({**r, "text": row["text"]}) + "\n")
    (args.out / "summary.json").write_text(
        json.dumps({"summaries": summaries, "agreement": agreement}, indent=2))

    print_report(summaries, agreement)
    print(f"\nPer-example results and summary.json written to {args.out}/", file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main())
