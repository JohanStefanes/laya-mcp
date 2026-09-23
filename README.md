# laya-mcp

Local [Laya](https://huggingface.co/convaiinnovations/laya) (multilingual, German + English) as an MCP server
and CLI for Claude Code. Laya decides the confident bulk of short classification items for free on this Mac;
Claude reviews the uncertain rest; you approve any write-back.

- **Registered with Claude Code** (user scope): `claude mcp get laya`
- **Skill**: `~/.claude/skills/laya/SKILL.md` (when to use Laya, confidence-gating protocol)
- **Pinned**: `laya==0.3.5`, weights at HF revision `1c5edc17…` in `models/` (git-ignored, ~650 MB)
- **Device**: auto (MPS on Apple Silicon: ~20–40 ms per item warm; cold load ~30–45 s, warmed at server start)

## Tools
`laya_classify_files` (bulk, results to disk) · `laya_decide` (one item) · `laya_calibrate` (fit profile) · `laya_status`

## CLI
```
uv run laya-run status
uv run laya-run decide "Mir wurde doppelt abgebucht" -q examples/support_questions.json
uv run laya-run classify ~/vault/Inbox -q examples/note_tagging.json
uv run laya-run calibrate examples/support_labelled.jsonl -q examples/support_questions.json --name support
uv run laya-run dashboard            # live view at http://localhost:8765
uv run laya-run serve                # localhost HTTP API for apps: POST /decide, GET /status (port 8766)
uv run --with httpx --with anthropic eval/compare.py --task eval/support_task.json --data eval/support_data.jsonl --sides laya
```

## Live dashboard
Every call from the MCP server and the CLI is appended to `~/.cache/laya-mcp/activity.jsonl` (override with
`LAYA_ACTIVITY_LOG`; rotated at 5 MB). `laya-run dashboard` serves a page on localhost that polls it every second:
each decision with its p_top, what needs review, bulk-run progress with rate and ETA, and model load state.
The log holds text snippets (first 140 chars), so the server binds to 127.0.0.1 only.

## Honest numbers so far
- Support routing (4 labels, 20 EN + 20 DE): 65% raw accuracy; after calibration, threshold 0.95 auto-decides
  ~28% of items at 100% (2-fold CV, small sample).
- Obsidian topic/actionable (6 notes, example labels): 7/12 correct, 3 confident errors.
  → Calibrate on 100–200 of your own labelled items per task before trusting the auto split.

## Layout
`src/laya_mcp/`: `core.py` (engine, pinning, calibration applied, truncation), `sources.py` (md/eml/mbox/jsonl/log loaders),
`runner.py` (bulk classify, calibration), `server.py` (MCP), `http_api.py` (`laya-run serve`), `cli.py`, `activity.py` + `dashboard.py`/`.html` (live view). Profiles are saved in `profiles/`, run results in `~/.cache/laya-mcp/runs/`.

## Remove
`claude mcp remove laya -s user && rm -rf ~/.claude/skills/laya`
