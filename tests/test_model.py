"""Tests against the real multilingual checkpoint (skipped when weights are absent)."""

import json
from pathlib import Path

import pytest

from laya_mcp import core, runner

EX = Path(__file__).resolve().parents[1] / "examples"
pytestmark = pytest.mark.skipif(not (core.MODELS_DIR / "multilingual" / "model.safetensors").exists(),
                                reason="multilingual weights not downloaded (laya-run download)")


@pytest.fixture(scope="module")
def engine():
    return core.Engine("multilingual")


@pytest.fixture(scope="module")
def questions():
    return json.loads((EX / "support_questions.json").read_text())


def test_german_and_english(engine, questions):
    for text, want in [("I was charged twice, please refund.", "billing"),
                       ("Ich kann mich nicht einloggen.", "account")]:
        a = engine.predict(text, questions, profile=None)["answers"]["team"]
        assert a["decision"] == want and 0 < a["p_top"] <= 1 and a["calibrated"] is False


def test_truncation_flag(engine, questions):
    short = engine.predict("kurz", questions, profile=None)
    long = engine.predict("Rechnung doppelt belastet. " * 400, questions, profile=None)
    assert not short["truncated"] and long["truncated"] and long["state_tokens"] > long["state_budget"]


def test_calibrate_then_classify(engine, questions, tmp_path, monkeypatch):
    monkeypatch.setattr(core, "PROFILES_DIR", tmp_path / "profiles")
    rep = runner.calibrate(engine, str(EX / "support_labelled.jsonl"), questions, "support-test")
    assert rep["report"]["team"]["n"] == 40 and rep["temperatures"]["team"] > 0
    # the fitted profile is picked up automatically for the same questions
    (tmp_path / "in.jsonl").write_text('{"id": 1, "text": "Bitte Rechnung stornieren"}\n{"id": 2, "text": "API timeout"}\n')
    out = runner.classify_files(engine, [str(tmp_path / "in.jsonl")], questions, out=str(tmp_path / "res.jsonl"))
    assert out["calibrated"] and out["profile"] == "support-test" and out["items"] == 2
    assert len((tmp_path / "res.jsonl").read_text().splitlines()) == 2
