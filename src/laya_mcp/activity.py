"""Append-only activity log (one JSON object per line) that `laya-run dashboard` tails live.

Both the MCP server and the CLI write here, so the dashboard shows every call whichever side made it.
Writing never raises: the log is for watching and must not break a classification.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

LOG_PATH = Path(os.environ.get("LAYA_ACTIVITY_LOG", Path.home() / ".cache" / "laya-mcp" / "activity.jsonl"))
MAX_BYTES = 5_000_000  # rotated to activity.jsonl.1 beyond this
TAIL_BYTES = 256_000  # how far back a fresh dashboard starts reading
SOURCE = "mcp"  # the CLI sets "cli"

_lock = threading.Lock()


def record(kind: str, **fields: Any) -> None:
    event = {"ts": datetime.now().isoformat(timespec="milliseconds"), "kind": kind, "source": SOURCE,
             "pid": os.getpid(), **fields}
    try:
        line = json.dumps(event, ensure_ascii=False, default=str) + "\n"
        with _lock:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            if LOG_PATH.exists() and LOG_PATH.stat().st_size > MAX_BYTES:
                LOG_PATH.replace(LOG_PATH.with_name(LOG_PATH.name + ".1"))
            with open(LOG_PATH, "a", encoding="utf-8") as f:
                f.write(line)
    except (OSError, TypeError, ValueError):
        pass


def answers_brief(answers: dict) -> dict:
    return {q: {"decision": a["decision"], "p_top": a["p_top"], "calibrated": a.get("calibrated", False)}
            for q, a in answers.items()}


def read_since(offset: int | None, max_bytes: int = 1_000_000) -> tuple[list[dict], int]:
    """Complete events after byte `offset` and the offset to continue from.

    `offset=None` starts near the end of the log. An offset past the end means the log was rotated,
    so reading restarts at 0.
    """
    try:
        size = LOG_PATH.stat().st_size
    except OSError:
        return [], 0
    skip_partial = False
    if offset is None:
        offset, skip_partial = max(0, size - TAIL_BYTES), size > TAIL_BYTES
    elif offset > size:
        offset = 0
    with open(LOG_PATH, "rb") as f:
        f.seek(offset)
        data = f.read(max_bytes)
    end = data.rfind(b"\n") + 1  # only whole lines; a half-written one is picked up next poll
    chunk = data[:end]
    if skip_partial:
        cut = chunk.find(b"\n") + 1
        chunk, offset = chunk[cut:], offset + cut
    events = []
    for line in chunk.splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            continue
    return events, offset + len(chunk)
