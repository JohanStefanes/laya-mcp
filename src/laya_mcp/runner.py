"""Bulk classification over files and calibration against labelled data."""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from . import activity, core
from .sources import load_items, snippet

THRESHOLD_GRID = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98]


# ---------------------------------------------------------------- bulk classify

def classify_files(engine: core.Engine, paths: str | list[str], questions: dict, source: str = "auto",
                   profile: str | None = None, threshold: float | None = None, out: str | None = None,
                   max_uncertain: int = 50) -> dict:
    """Classify every item; write all results to `out`; return a compact summary.

    An item is `uncertain` when any question's p_top is below the threshold or its state was
    truncated. The summary lists at most `max_uncertain` of them so Claude reviews only those.
    """
    questions = core.normalize_questions(questions)
    prof = core.load_profile(profile) if profile else core.find_profile_for(questions, engine.checkpoint)
    if threshold is None:
        threshold = (prof or {}).get("recommended_threshold") or 0.8
    items = load_items(paths, source)
    if not items:
        activity.record("error", tool="classify", error=f"no supported files matched {paths!r}")
        raise FileNotFoundError(f"no supported files matched {paths!r}")

    run_id = f"{datetime.now():%Y%m%d-%H%M%S}"
    out_path = Path(out).expanduser() if out else core.RUNS_DIR / f"{run_id}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    activity.record("run_start", run=run_id, task="classify", items=len(items), threshold=threshold,
                    calibrated=prof is not None, profile=(prof or {}).get("name"), questions=list(questions),
                    paths=paths if isinstance(paths, list) else [paths], results_file=str(out_path))
    counts = {qid: Counter() for qid in questions}
    uncertain, errors, n_trunc, n_auto = [], [], 0, 0
    t0 = time.perf_counter()
    with open(out_path, "w") as f:
        for i, item in enumerate(items, 1):
            try:
                res = engine.predict(item["state"], questions, profile=prof)
            except Exception as e:  # keep going; report at the end
                errors.append({"id": item["id"], "error": f"{type(e).__name__}: {e}"})
                activity.record("item_error", run=run_id, i=i, n=len(items), id=item["id"], error=errors[-1]["error"])
                continue
            ans = res["answers"]
            low = [qid for qid, a in ans.items() if a["p_top"] < threshold]
            auto = not low and not res["truncated"]
            n_auto += auto
            n_trunc += res["truncated"]
            for qid, a in ans.items():
                counts[qid][str(a["decision"])] += 1
            row = {"id": item["id"], "auto": auto, "low_confidence": low, "truncated": res["truncated"],
                   "answers": {q: {"decision": a["decision"], "p_top": a["p_top"]} for q, a in ans.items()},
                   "snippet": item["snippet"]}
            if item.get("meta"):
                row["meta"] = item["meta"]
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            activity.record("item", run=run_id, i=i, n=len(items), id=item["id"], auto=auto, low_confidence=low,
                            truncated=res["truncated"], threshold=threshold, answers=activity.answers_brief(ans),
                            snippet=item["snippet"], latency_ms=res["latency_ms"])
            if not auto and len(uncertain) < max_uncertain:
                uncertain.append({k: row[k] for k in ("id", "answers", "low_confidence", "truncated", "snippet")})

    n_ok = len(items) - len(errors)
    seconds = round(time.perf_counter() - t0, 1)
    activity.record("run_end", run=run_id, task="classify", items=len(items), auto_decided=n_auto,
                    uncertain_total=n_ok - n_auto, error_total=len(errors), seconds=seconds,
                    results_file=str(out_path))
    return {
        "items": len(items),
        "auto_decided": n_auto,
        "auto_share": round(n_auto / n_ok, 3) if n_ok else 0.0,
        "threshold": threshold,
        "calibrated": prof is not None,
        "profile": (prof or {}).get("name"),
        "truncated": n_trunc,
        "counts": {q: dict(c.most_common()) for q, c in counts.items()},
        "uncertain_total": n_ok - n_auto,
        "uncertain_shown": uncertain,
        "errors": errors[:20],
        "error_total": len(errors),
        "results_file": str(out_path),
        "seconds": seconds,
        "note": None if prof else "No calibration profile: p_top is Laya's raw, usually over-confident "
                                  "probability. Treat the auto/uncertain split as advisory.",
    }


# ---------------------------------------------------------------- calibration

def label_index(q: dict, value: Any) -> int:
    keys = core.option_keys(q)
    if q["type"] == "noul":
        if isinstance(value, str):
            v = value.strip().lower()
            if v in ("yes", "true", "1", "ja", "y"):
                return 1
            if v in ("no", "false", "0", "nein", "n"):
                return 0
            raise ValueError(f"noul label must be yes/no, got {value!r}")
        return int(bool(value))
    if q["type"] == "score":
        if isinstance(value, str) and value in q["criteria"]:
            return q["criteria"].index(value)
        return int(value)
    if value not in keys:
        raise ValueError(f"label {value!r} is not an option ({keys})")
    return keys.index(value)


def nll(P: np.ndarray, y: np.ndarray, t: float) -> float:
    return -sum(math.log(max(core.apply_temperature(p, t)[i], 1e-12)) for p, i in zip(P, y)) / len(y)


def fit_temperature(P: list[np.ndarray], y: list[int]) -> float:
    """Temperature minimising log-loss, by golden-section search over log(t) in [0.2, 20]."""
    lo, hi = math.log(0.2), math.log(20.0)
    g = (math.sqrt(5) - 1) / 2
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    fa, fb = nll(P, y, math.exp(a)), nll(P, y, math.exp(b))
    for _ in range(60):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - g * (hi - lo)
            fa = nll(P, y, math.exp(a))
        else:
            lo, a, fa = a, b, fb
            b = lo + g * (hi - lo)
            fb = nll(P, y, math.exp(b))
    return round(math.exp((lo + hi) / 2), 4)


def ece(conf: list[float], correct: list[bool], bins: int = 10) -> float:
    total, n = 0.0, len(conf)
    for b in range(bins):
        sel = [(c, ok) for c, ok in zip(conf, correct)
               if b / bins <= c < (b + 1) / bins or (b == bins - 1 and c == 1.0)]
        if sel:
            total += len(sel) / n * abs(sum(c for c, _ in sel) / len(sel) - sum(ok for _, ok in sel) / len(sel))
    return round(total, 4)


def coverage_table(conf: list[float], correct: list[bool]) -> list[dict]:
    rows = []
    for t in THRESHOLD_GRID:
        sel = [ok for c, ok in zip(conf, correct) if c >= t]
        rows.append({"threshold": t, "coverage": round(len(sel) / len(conf), 3),
                     "accuracy": round(sum(sel) / len(sel), 3) if sel else None, "n": len(sel)})
    return rows


def recommend_threshold(table: list[dict], target: float, min_n: int = 10) -> float | None:
    for row in table:  # grid is ascending: the first that meets target keeps the most coverage
        if row["accuracy"] is not None and row["n"] >= min_n and row["accuracy"] >= target:
            return row["threshold"]
    return None


def load_labelled(path: str | Path, questions: dict) -> list[dict]:
    rows = []
    for n, line in enumerate(Path(path).expanduser().read_text().splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        state = rec.get("state", rec.get("text"))
        if state is None:
            raise ValueError(f"line {n}: needs 'text' or 'state'")
        labels = rec.get("labels")
        if labels is None:
            if len(questions) != 1 or "label" not in rec:
                raise ValueError(f"line {n}: needs 'labels': {{question_id: label}}")
            labels = {next(iter(questions)): rec["label"]}
        rows.append({"state": state, "labels": labels})
    return rows


def calibrate(engine: core.Engine, labelled_path: str, questions: dict, profile_name: str,
              target_accuracy: float = 0.95) -> dict:
    """Fit one temperature per question, report honest (2-fold cross-validated) metrics, save a profile."""
    questions = core.normalize_questions(questions)
    rows = load_labelled(labelled_path, questions)
    run_id = f"cal-{datetime.now():%Y%m%d-%H%M%S}"
    activity.record("run_start", run=run_id, task="calibrate", items=len(rows), profile=profile_name,
                    questions=list(questions), paths=[str(labelled_path)])
    per_q: dict[str, dict] = {qid: {"P": [], "y": [], "idx": []} for qid in questions}
    for i, row in enumerate(rows):
        raw = engine.predict(row["state"], questions, profile=None)["answers"]
        activity.record("run_progress", run=run_id, i=i + 1, n=len(rows))
        for qid, q in questions.items():
            if qid not in row["labels"]:
                continue
            d = per_q[qid]
            d["P"].append(np.array([raw[qid]["probabilities"][k] for k in core.option_keys(q)])
                          if q["type"] != "noul" else np.array([1 - raw[qid]["noul"], raw[qid]["noul"]]))
            d["y"].append(label_index(q, row["labels"][qid]))
            d["idx"].append(i)

    temps, report = {}, {}
    for qid, d in per_q.items():
        P, y = d["P"], d["y"]
        if len(y) < 10:
            report[qid] = {"skipped": f"only {len(y)} labelled examples (need >= 10)"}
            continue
        temps[qid] = fit_temperature(P, y)
        raw_conf = [float(p.max()) for p in P]
        raw_ok = [int(p.argmax()) == t for p, t in zip(P, y)]
        # 2-fold CV: temperature fitted on one half, scored on the other, so the numbers are not flattering
        cv_conf, cv_ok = [0.0] * len(y), [False] * len(y)
        for fold in (0, 1):
            train = [j for j in range(len(y)) if j % 2 != fold]
            t = fit_temperature([P[j] for j in train], [y[j] for j in train])
            for j in range(len(y)):
                if j % 2 == fold:
                    p = core.apply_temperature(P[j], t)
                    cv_conf[j], cv_ok[j] = float(p.max()), int(p.argmax()) == y[j]
        table = coverage_table(cv_conf, cv_ok)
        report[qid] = {
            "n": len(y),
            "temperature": temps[qid],
            "accuracy": round(sum(raw_ok) / len(y), 3),
            "ece_raw": ece(raw_conf, raw_ok),
            "ece_calibrated_cv": ece(cv_conf, cv_ok),
            "coverage_cv": table,
            "recommended_threshold": recommend_threshold(table, target_accuracy),
        }

    if not temps:
        raise ValueError("no question had enough labelled examples to calibrate")
    # one threshold for the whole task: the strictest per-question recommendation
    per_q_thresholds = [r["recommended_threshold"] for r in report.values() if "temperature" in r]
    overall = None if None in per_q_thresholds else max(per_q_thresholds)

    profile = {
        "name": profile_name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "checkpoint": engine.checkpoint,
        "revision": core.REVISION,
        "questions_hash": core.questions_hash(questions),
        "questions": questions,
        "temperatures": temps,
        "target_accuracy": target_accuracy,
        "recommended_threshold": overall,
        "n": len(rows),
        "report": report,
    }
    core.PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    activity.record("run_end", run=run_id, task="calibrate", items=len(rows), profile=profile_name,
                    temperatures=temps, recommended_threshold=overall)
    (core.PROFILES_DIR / f"{profile_name}.json").write_text(json.dumps(profile, indent=2, ensure_ascii=False))
    return {k: profile[k] for k in ("name", "checkpoint", "temperatures", "recommended_threshold", "n", "report")} | {
        "profile_file": str(core.PROFILES_DIR / f"{profile_name}.json"),
        "note": None if overall else f"No threshold reaches {target_accuracy:.0%} accuracy on >= 10 items for "
                                     "every question: keep Claude/human review on, or add clearer criteria/more labels.",
    }


def decide(engine: core.Engine, state: Any, questions: dict, profile: str | None = None) -> dict:
    try:
        res = engine.predict(state, questions, profile=core.load_profile(profile) if profile else "auto")
    except Exception as e:
        activity.record("error", tool="decide", error=f"{type(e).__name__}: {e}", snippet=snippet(state))
        raise
    res["snippet"] = snippet(state)
    activity.record("decide", answers=activity.answers_brief(res["answers"]), truncated=res["truncated"],
                    profile=res["profile"], latency_ms=res["latency_ms"], snippet=res["snippet"])
    return res
