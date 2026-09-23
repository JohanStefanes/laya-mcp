"""Turn files into Laya states: Obsidian notes, emails, JSONL records, log/text lines."""

from __future__ import annotations

import email
import email.policy
import glob
import json
import mailbox
import re
from pathlib import Path
from typing import Any, Iterator

import yaml

SUFFIX_SOURCE = {".md": "markdown", ".eml": "eml", ".mbox": "mbox", ".jsonl": "jsonl",
                 ".log": "lines", ".txt": "text"}
SKIP_DIRS = {".obsidian", ".git", ".trash", "node_modules", ".venv", "__pycache__"}


def expand_paths(paths: str | list[str]) -> list[Path]:
    """Files from paths, directories (recursive) and globs (`**` supported), deduplicated."""
    if isinstance(paths, str):
        paths = [paths]
    out: dict[Path, None] = {}
    for spec in paths:
        spec = str(Path(spec).expanduser())
        hits = [Path(h) for h in glob.glob(spec, recursive=True)] if glob.has_magic(spec) else [Path(spec)]
        for h in hits:
            if h.is_dir():
                for f in sorted(h.rglob("*")):
                    if f.is_file() and f.suffix.lower() in SUFFIX_SOURCE and not SKIP_DIRS & set(f.parts):
                        out[f] = None
            elif h.is_file():
                out[h] = None
            elif not glob.has_magic(spec):
                raise FileNotFoundError(spec)
    return list(out)


# ---------------------------------------------------------------- markdown / Obsidian

_FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*(\n|\Z)", re.S)
_CODE_FENCE = re.compile(r"```.*?```", re.S)
_EMBED = re.compile(r"!\[\[[^\]]*\]\]|!\[[^\]]*\]\([^)]*\)")
_WIKILINK = re.compile(r"\[\[([^\]|#]*)(?:#[^\]|]*)?(?:\|([^\]]*))?\]\]")
_MDLINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_COMMENT = re.compile(r"<!--.*?-->|%%.*?%%", re.S)


def parse_markdown(text: str) -> tuple[dict, str]:
    """(frontmatter dict, cleaned body) for an Obsidian note."""
    meta: dict = {}
    m = _FRONTMATTER.match(text)
    if m:
        try:
            meta = yaml.safe_load(m.group(1)) or {}
        except yaml.YAMLError:
            meta = {}
        text = text[m.end():]
    text = _COMMENT.sub(" ", text)
    text = _CODE_FENCE.sub(" [code] ", text)
    text = _EMBED.sub(" ", text)
    text = _WIKILINK.sub(lambda m: m.group(2) or m.group(1), text)
    text = _MDLINK.sub(r"\1", text)
    text = re.sub(r"^\s*#{1,6}\s*", "", text, flags=re.M)  # heading markers
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return (meta if isinstance(meta, dict) else {}), text


def markdown_items(path: Path) -> Iterator[dict]:
    meta, body = parse_markdown(path.read_text(errors="replace"))
    yield {"id": str(path), "state": {"title": path.stem, "text": body},
           "meta": {"tags": meta.get("tags")}}


# ---------------------------------------------------------------- email

def _message_state(msg) -> dict:
    from laya import clean_email_body
    body = ""
    part = msg.get_body(preferencelist=("plain", "html")) if hasattr(msg, "get_body") else None
    if part is not None:
        body = part.get_content()
        if part.get_content_type() == "text/html":
            body = re.sub(r"<[^>]+>", " ", body)
    state = {"subject": str(msg.get("subject", "")).strip(), "body": clean_email_body(body)}
    if msg.get("from"):
        state["from"] = str(msg["from"])
    return state


def eml_items(path: Path) -> Iterator[dict]:
    with open(path, "rb") as f:
        msg = email.message_from_binary_file(f, policy=email.policy.default)
    yield {"id": str(path), "state": _message_state(msg)}


def mbox_items(path: Path) -> Iterator[dict]:
    box = mailbox.mbox(path, factory=lambda f: email.message_from_binary_file(f, policy=email.policy.default))
    for i, msg in enumerate(box):
        yield {"id": f"{path}#{msg.get('message-id') or i}", "state": _message_state(msg)}


# ---------------------------------------------------------------- records / lines

def jsonl_items(path: Path) -> Iterator[dict]:
    for n, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        if isinstance(rec, dict):
            state = rec.get("state", rec.get("text", {k: v for k, v in rec.items() if k not in ("id", "label", "labels")}))
            yield {"id": f"{path}:{rec.get('id', n)}", "state": state, "record": rec}
        else:
            yield {"id": f"{path}:{n}", "state": rec}


def line_items(path: Path) -> Iterator[dict]:
    for n, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        if line.strip():
            yield {"id": f"{path}:{n}", "state": line.strip()}


def text_items(path: Path) -> Iterator[dict]:
    yield {"id": str(path), "state": path.read_text(errors="replace").strip()}


LOADERS = {"markdown": markdown_items, "eml": eml_items, "mbox": mbox_items,
           "jsonl": jsonl_items, "lines": line_items, "text": text_items}


def load_items(paths: str | list[str], source: str = "auto") -> list[dict]:
    """Items {id, state, snippet} from every file. `source` forces a loader for all files."""
    if source != "auto" and source not in LOADERS:
        raise ValueError(f"source must be 'auto' or one of {sorted(LOADERS)}")
    items = []
    for path in expand_paths(paths):
        kind = source if source != "auto" else SUFFIX_SOURCE.get(path.suffix.lower(), "text")
        for item in LOADERS[kind](path):
            item["snippet"] = snippet(item["state"])
            items.append(item)
    return items


def snippet(state: Any, n: int = 140) -> str:
    if isinstance(state, dict):
        text = " | ".join(str(v) for v in state.values() if v)
    else:
        text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:n] + ("…" if len(text) > n else "")
