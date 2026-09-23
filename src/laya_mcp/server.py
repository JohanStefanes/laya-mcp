"""MCP server exposing Laya to Claude Code (stdio)."""

from __future__ import annotations

import sys
import threading
from typing import Any

from mcp.server.mcpserver import MCPServer

from . import core, runner

INSTRUCTIONS = """\
Laya is a small local classifier (German + English) that answers typed questions about a short text:
choice (pick one of <= 20 labels), score (ordered levels), noul (yes/no probability).
Use it for MANY short items with a fixed label set; judge single items yourself.
Every answer has `decision` and `p_top` (probability of that decision). Only trust p_top when
`calibrated` is true; otherwise treat it as advisory. Inputs beyond ~750 tokens are truncated.
For files use laya_classify_files so the items never pass through your context.
The Claude Code `laya` skill has the full protocol."""

mcp = MCPServer("laya", instructions=INSTRUCTIONS)
engine = core.Engine()

QUESTIONS_DOC = (
    "Jev-style questions: {id: {type: 'choice'|'score'|'noul', instructions: str, criteria?}}. "
    "choice criteria: {label: description|null} (2-20 labels). score criteria: ordered list of level "
    "descriptions, lowest first. noul: no criteria. One narrow, concrete question per id works best."
)


@mcp.tool(description=(
    "Classify ONE text/record with Laya. `state` is a string or a JSON object (e.g. {subject, body}). "
    + QUESTIONS_DOC + " `profile` names a calibration profile; by default a profile fitted on exactly "
    "these questions is applied automatically. Returns decision + p_top per question, and `truncated`."))
def laya_decide(state: str | dict[str, Any] | list[Any], questions: dict[str, Any],
                profile: str | None = None) -> dict[str, Any]:
    return runner.decide(engine, state, questions, profile)


@mcp.tool(description=(
    "Classify MANY items from files and write every result to a JSONL file on disk. `paths`: files, "
    "folders (recursive) or globs like '~/vault/**/*.md'. Supported: .md (Obsidian notes: frontmatter, "
    "links and code stripped), .eml/.mbox (emails), .jsonl (records with text/state), .log (one item "
    "per line), .txt (whole file). `source` forces one loader: markdown|eml|mbox|jsonl|lines|text. "
    + QUESTIONS_DOC + " Items whose p_top is below `threshold` (default: profile's recommendation "
    "or 0.8) or that were truncated come back as `uncertain_shown` (max 50) for you to review; "
    "everything else is auto-decided. Read `results_file` only if you need more."))
def laya_classify_files(paths: list[str], questions: dict[str, Any], source: str = "auto",
                        profile: str | None = None, threshold: float | None = None,
                        out: str | None = None) -> dict[str, Any]:
    return runner.classify_files(engine, paths, questions, source, profile, threshold, out)


@mcp.tool(description=(
    "Fit a calibration profile from labelled examples so p_top becomes a trustworthy probability "
    "and a safe auto-decide threshold is recommended. `labelled_path`: JSONL, one "
    "{\"text\" or \"state\": ..., \"labels\": {question_id: label}} per line (or \"label\" when there is "
    "a single question). Choice labels are option keys, score labels are level indexes, noul labels "
    "are yes/no. Needs >= 10 labels per question; 100-200 recommended. Uses the same `questions` "
    "that will be used later. Reports 2-fold cross-validated accuracy/ECE per threshold."))
def laya_calibrate(labelled_path: str, questions: dict[str, Any], profile_name: str,
                   target_accuracy: float = 0.95) -> dict[str, Any]:
    return runner.calibrate(engine, labelled_path, questions, profile_name, target_accuracy)


@mcp.tool(description="Laya status: checkpoint, device, whether the model is loaded, pinned revision, "
                      "and saved calibration profiles with their recommended thresholds.")
def laya_status() -> dict[str, Any]:
    return engine.status()


def _warm() -> None:
    try:
        engine.agent()  # ~30-45 s cold; done in the background so tool listing stays instant
    except Exception as e:  # surfaced again on first tool call
        print(f"laya: warm-up failed: {e}", file=sys.stderr)


def main() -> None:
    threading.Thread(target=_warm, daemon=True).start()
    mcp.run("stdio")


if __name__ == "__main__":
    main()
