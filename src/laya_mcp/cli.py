"""laya-run: the same engine as the MCP server, for scripts and quick checks.

  laya-run status
  laya-run decide "Mir wurde doppelt abgebucht" -q questions.json
  laya-run classify ~/vault/Inbox -q questions.json [--threshold 0.9] [--out results.jsonl]
  laya-run calibrate labelled.jsonl -q questions.json --name email-triage
  laya-run dashboard [--port 8765]     live view of every Laya call (MCP server and CLI)
  laya-run serve [--port 8766]         localhost HTTP API (POST /decide) for apps
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import activity, core, runner


def _questions(path: str) -> dict:
    return json.loads(Path(path).expanduser().read_text())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="laya-run", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", choices=list(core.CHECKPOINTS))
    ap.add_argument("--device", help="cpu | mps | cuda (default: auto)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status")
    sub.add_parser("download", help="fetch the pinned checkpoint weights")

    d = sub.add_parser("decide")
    d.add_argument("state", help="text, or @file.json for a JSON state")
    d.add_argument("-q", "--questions", required=True)
    d.add_argument("--profile")

    c = sub.add_parser("classify")
    c.add_argument("paths", nargs="+")
    c.add_argument("-q", "--questions", required=True)
    c.add_argument("--source", default="auto")
    c.add_argument("--profile")
    c.add_argument("--threshold", type=float)
    c.add_argument("--out")

    k = sub.add_parser("calibrate")
    k.add_argument("labelled")
    k.add_argument("-q", "--questions", required=True)
    k.add_argument("--name", required=True)
    k.add_argument("--target", type=float, default=0.95)

    w = sub.add_parser("dashboard", help="serve a live view of the activity log")
    w.add_argument("--port", type=int, default=8765)
    w.add_argument("--no-open", action="store_true", help="don't open a browser tab")

    v = sub.add_parser("serve", help="localhost HTTP API: POST /decide, GET /status")
    v.add_argument("--port", type=int, default=8766)

    a = ap.parse_args(argv)
    if a.cmd == "dashboard":  # needs no model
        from . import dashboard
        dashboard.serve(a.port, open_browser=not a.no_open)
        return
    activity.SOURCE = "cli"
    engine = core.Engine(a.checkpoint, a.device)
    if a.cmd == "serve":
        from . import http_api
        http_api.serve(engine, a.port)
        return

    if a.cmd == "status":
        out = engine.status()
    elif a.cmd == "download":
        out = {"path": str(core.ensure_downloaded(engine.checkpoint))}
    elif a.cmd == "decide":
        state = json.loads(Path(a.state[1:]).read_text()) if a.state.startswith("@") else a.state
        out = runner.decide(engine, state, _questions(a.questions), a.profile)
    elif a.cmd == "classify":
        out = runner.classify_files(engine, a.paths, _questions(a.questions), a.source, a.profile, a.threshold, a.out)
    else:
        out = runner.calibrate(engine, a.labelled, _questions(a.questions), a.name, a.target)
    json.dump(out, sys.stdout, indent=2, ensure_ascii=False, default=str)
    print()


if __name__ == "__main__":
    main()
