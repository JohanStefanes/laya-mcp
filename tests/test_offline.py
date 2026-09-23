"""Tests that need no model: question validation, calibration math, file loaders."""

import json
import random

import numpy as np
import pytest

from laya_mcp import core, runner
from laya_mcp.sources import load_items, parse_markdown


# ---------------------------------------------------------------- questions

def test_choice_list_becomes_mapping():
    q = core.normalize_questions({"a": {"type": "choice", "instructions": "x", "criteria": ["p", "q"]}})
    assert q["a"]["criteria"] == {"p": None, "q": None}


def test_too_many_options_rejected():
    crit = {f"l{i}": None for i in range(core.MAX_OPTIONS + 1)}
    with pytest.raises(core.QuestionError, match="coarse choice"):
        core.normalize_questions({"a": {"type": "choice", "instructions": "x", "criteria": crit}})


@pytest.mark.parametrize("q", [
    {"type": "choice", "instructions": "x", "criteria": {"only": None}},
    {"type": "score", "instructions": "x", "criteria": {"a": 1}},
    {"type": "nope", "instructions": "x"},
    {"type": "noul"},
])
def test_invalid_questions(q):
    with pytest.raises(core.QuestionError):
        core.normalize_questions({"a": q})


def test_questions_hash_is_order_independent():
    a = {"x": {"type": "noul", "instructions": "i"}, "y": {"type": "noul", "instructions": "j"}}
    b = dict(reversed(list(a.items())))
    assert core.questions_hash(a) == core.questions_hash(b)


# ---------------------------------------------------------------- calibration

def test_temperature_one_is_identity():
    p = np.array([0.7, 0.2, 0.1])
    assert np.allclose(core.apply_temperature(p, 1.0), p)


def overconfident_sample(n=600, seed=0):
    """True accuracy ~70%, but the model reports sharpened (over-confident) probabilities."""
    rng = random.Random(seed)
    P, y = [], []
    for _ in range(n):
        true = rng.randrange(3)
        pred = true if rng.random() < 0.7 else rng.choice([k for k in range(3) if k != true])
        honest = np.full(3, 0.15)
        honest[pred] = 0.7
        P.append(core.apply_temperature(honest, 0.3))  # sharpen: over-confident
        y.append(true)
    return P, y


def test_fit_temperature_recovers_overconfidence():
    P, y = overconfident_sample()
    t = runner.fit_temperature(P, y)
    assert 2.5 < t < 4.0  # undoes the 0.3 sharpening (1/0.3 ≈ 3.3)
    raw = [float(p.max()) for p in P]
    ok = [int(p.argmax()) == t_ for p, t_ in zip(P, y)]
    cal = [float(core.apply_temperature(p, t).max()) for p in P]
    assert runner.ece(cal, ok) < runner.ece(raw, ok) / 3


def test_recommend_threshold():
    table = [{"threshold": 0.5, "accuracy": 0.8, "n": 100}, {"threshold": 0.8, "accuracy": 0.96, "n": 40},
             {"threshold": 0.9, "accuracy": 0.99, "n": 5}]
    assert runner.recommend_threshold(table, 0.95) == 0.8
    assert runner.recommend_threshold(table, 0.999) is None


@pytest.mark.parametrize("qtype,value,expected", [
    ("noul", "ja", 1), ("noul", "No", 0), ("noul", True, 1),
    ("score", 2, 2), ("score", "high", 2), ("choice", "b", 1),
])
def test_label_index(qtype, value, expected):
    q = {"noul": {"type": "noul"},
         "score": {"type": "score", "criteria": ["low", "mid", "high"]},
         "choice": {"type": "choice", "criteria": {"a": None, "b": None}}}[qtype]
    assert runner.label_index(q, value) == expected


# ---------------------------------------------------------------- sources

NOTE = """---
tags: [projekt, idee]
aliases: Test
---
# Überschrift

Siehe [[Andere Notiz|die andere Notiz]] und [[Ziel#Abschnitt]] und [Link](https://x.y).
![[bild.png]]
```python
print("code")
```
%% privater Kommentar %%
Größe: groß, Straße.
"""


def test_parse_markdown():
    meta, body = parse_markdown(NOTE)
    assert meta["tags"] == ["projekt", "idee"]
    assert "die andere Notiz" in body and "Ziel" in body and "Link" in body
    for gone in ("[[", "https://", "bild.png", 'print("code")', "privater", "#"):
        assert gone not in body
    assert "Größe: groß, Straße." in body


def test_load_items_mixed(tmp_path):
    vault = tmp_path / "vault"
    (vault / ".obsidian").mkdir(parents=True)
    (vault / "a.md").write_text(NOTE)
    (vault / ".obsidian" / "skip.md").write_text("no")
    (tmp_path / "app.log").write_text("ERROR db down\n\nINFO ok\n")
    (tmp_path / "recs.jsonl").write_text(json.dumps({"id": 7, "text": "hallo"}) + "\n")
    (tmp_path / "m.eml").write_bytes(
        "From: a@b.de\nSubject: Rechnung doppelt\nContent-Type: text/plain; charset=utf-8\n\n"
        "Bitte erstatten.\n\nOn Mon, X wrote:\n> alt\n".encode())
    items = load_items([str(vault), str(tmp_path / "*.log"), str(tmp_path / "recs.jsonl"), str(tmp_path / "m.eml")])
    by_id = {i["id"].split("/")[-1]: i for i in items}
    assert set(by_id) == {"a.md", "app.log:1", "app.log:3", "recs.jsonl:7", "m.eml"}
    assert by_id["a.md"]["state"]["title"] == "a"
    assert by_id["recs.jsonl:7"]["state"] == "hallo"
    email = by_id["m.eml"]["state"]
    assert email["subject"] == "Rechnung doppelt" and "erstatten" in email["body"] and "alt" not in email["body"]


def test_missing_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_items(str(tmp_path / "nope.md"))


# ---------------------------------------------------------------- activity log

def test_activity_read_since(tmp_path, monkeypatch):
    from laya_mcp import activity
    monkeypatch.setattr(activity, "LOG_PATH", tmp_path / "activity.jsonl")
    assert activity.read_since(None) == ([], 0)
    activity.record("decide", snippet="a")
    activity.record("decide", snippet="b")
    events, off = activity.read_since(None)
    assert [e["snippet"] for e in events] == ["a", "b"]
    assert activity.read_since(off) == ([], off)
    with open(activity.LOG_PATH, "a") as f:
        f.write('{"kind": "half')  # a line still being written is not returned yet
    activity_events, off2 = activity.read_since(off)
    assert activity_events == [] and off2 == off
    activity.LOG_PATH.write_text('{"kind": "x"}\n')  # rotated: offset past the end restarts at 0
    assert [e["kind"] for e in activity.read_since(off)[0]] == ["x"]


def test_activity_tail_skips_partial_first_line(tmp_path, monkeypatch):
    from laya_mcp import activity
    monkeypatch.setattr(activity, "LOG_PATH", tmp_path / "activity.jsonl")
    monkeypatch.setattr(activity, "TAIL_BYTES", 300)
    for i in range(10):
        activity.record("decide", i=i)
    events, _ = activity.read_since(None)
    assert 0 < len(events) < 10 and events[-1]["i"] == 9 and all("kind" in e for e in events)
