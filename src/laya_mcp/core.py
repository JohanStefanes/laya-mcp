"""Laya engine: pinned local checkpoints, question validation, calibration, truncation flags.

Every answer gets three fields on top of Laya's own output:
  decision   the chosen label / score level / yes-no as a plain value
  p_top      probability of that decision after calibration (use THIS for thresholds;
             Laya's own `confidence` is 1 - normalised entropy, not a probability of being right)
  calibrated whether a calibration profile was applied to this question
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_TF", "0")  # transformers + TensorFlow can deadlock model construction

import numpy as np

REPO = "convaiinnovations/laya"
REVISION = "1c5edc17a7acd8701df6fc341c0d179f1c62c982"  # pinned: new weights never arrive silently
CHECKPOINTS = {"multilingual": "multilingual", "english": ""}  # name -> subfolder in REPO
MAX_OPTIONS = 20  # accuracy falls off sharply beyond this (Banking77: 0.43)

PROJECT_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = Path(os.environ.get("LAYA_MODELS_DIR", PROJECT_DIR / "models" / "laya"))
PROFILES_DIR = Path(os.environ.get("LAYA_PROFILES_DIR", PROJECT_DIR / "profiles"))
RUNS_DIR = Path(os.environ.get("LAYA_RUNS_DIR", Path.home() / ".cache" / "laya-mcp" / "runs"))


class QuestionError(ValueError):
    pass


# ---------------------------------------------------------------- questions

def normalize_questions(questions: dict[str, Any]) -> dict[str, dict]:
    """Validate Jev-shaped questions and return a canonical copy."""
    if not isinstance(questions, dict) or not questions:
        raise QuestionError("questions must be a non-empty object {id: {type, instructions, criteria?}}")
    out = {}
    for qid, q in questions.items():
        if not isinstance(q, dict) or q.get("type") not in ("choice", "score", "noul"):
            raise QuestionError(f"{qid}: type must be 'choice', 'score' or 'noul'")
        if not q.get("instructions"):
            raise QuestionError(f"{qid}: instructions are required")
        q = dict(q)
        crit = q.get("criteria")
        if q["type"] == "choice":
            if isinstance(crit, list):
                crit = {c: None for c in crit}
            if not isinstance(crit, dict) or len(crit) < 2:
                raise QuestionError(f"{qid}: choice needs criteria with at least 2 options")
            if len(crit) > MAX_OPTIONS:
                raise QuestionError(
                    f"{qid}: {len(crit)} options; Laya is unreliable above {MAX_OPTIONS}. "
                    "Split into a coarse choice (groups) followed by a fine choice within the group.")
            q["criteria"] = crit
        elif q["type"] == "score":
            if not isinstance(crit, list) or len(crit) < 2:
                raise QuestionError(f"{qid}: score needs criteria as an ordered list of >= 2 levels")
        elif crit is None:
            q.pop("criteria", None)
        out[qid] = q
    return out


def questions_hash(questions: dict) -> str:
    return hashlib.sha256(json.dumps(questions, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def option_keys(q: dict) -> list[str]:
    if q["type"] == "choice":
        return list(q["criteria"])
    if q["type"] == "score":
        return [str(i) for i in range(len(q["criteria"]))]
    return ["no", "yes"]


def raw_probs(ans: dict, q: dict) -> np.ndarray:
    """Probability vector in option_keys order."""
    if q["type"] == "noul":
        p1 = float(ans["noul"])
        return np.array([1.0 - p1, p1])
    return np.array([float(ans["probabilities"][k]) for k in option_keys(q)])


def apply_temperature(p: np.ndarray, t: float) -> np.ndarray:
    """softmax(log p / t): identical to rescaling Laya's logits by an extra temperature."""
    z = np.log(np.clip(p, 1e-9, 1.0)) / t
    z = np.exp(z - z.max())
    return z / z.sum()


def finalize(ans: dict, q: dict, p: np.ndarray, calibrated: bool) -> dict:
    keys = option_keys(q)
    i = int(p.argmax())
    out = {"type": q["type"], "p_top": round(float(p[i]), 4), "calibrated": calibrated}
    if q["type"] == "choice":
        out.update(decision=keys[i], probabilities={k: round(float(v), 4) for k, v in zip(keys, p)})
    elif q["type"] == "score":
        out.update(decision=i, level=q["criteria"][i],
                   expected=round(float((np.arange(len(p)) * p).sum()), 4),
                   probabilities={k: round(float(v), 4) for k, v in zip(keys, p)})
    else:
        out.update(decision=bool(p[1] >= 0.5), noul=round(float(p[1]), 4))
    out["laya_confidence"] = ans.get("confidence")
    return out


# ---------------------------------------------------------------- profiles

def load_profile(name: str) -> dict:
    path = PROFILES_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"no calibration profile {name!r} in {PROFILES_DIR}")
    return json.loads(path.read_text())


def list_profiles() -> list[dict]:
    if not PROFILES_DIR.exists():
        return []
    out = []
    for p in sorted(PROFILES_DIR.glob("*.json")):
        d = json.loads(p.read_text())
        out.append({"name": p.stem, "questions": list(d.get("temperatures", {})),
                    "checkpoint": d.get("checkpoint"), "thresholds": d.get("recommended_threshold"),
                    "n": d.get("n")})
    return out


def find_profile_for(questions: dict, checkpoint: str) -> dict | None:
    """Auto-apply a profile fitted on exactly these questions and this checkpoint."""
    h = questions_hash(questions)
    if PROFILES_DIR.exists():
        for p in PROFILES_DIR.glob("*.json"):
            d = json.loads(p.read_text())
            if d.get("questions_hash") == h and d.get("checkpoint") == checkpoint:
                return d
    return None


# ---------------------------------------------------------------- engine

def ensure_downloaded(checkpoint: str) -> Path:
    sub = CHECKPOINTS[checkpoint]
    target = MODELS_DIR / sub if sub else MODELS_DIR
    if not (target / "model.safetensors").exists():
        from huggingface_hub import snapshot_download
        prefix = f"{sub}/" if sub else ""
        snapshot_download(REPO, revision=REVISION, local_dir=MODELS_DIR, allow_patterns=[
            prefix + n for n in ("rl_agent_config.json", "model.safetensors", "tokenizer/*", "encoder/*")])
    return target


class Engine:
    def __init__(self, checkpoint: str | None = None, device: str | None = None):
        self.checkpoint = checkpoint or os.environ.get("LAYA_CHECKPOINT", "multilingual")
        if self.checkpoint not in CHECKPOINTS:
            raise ValueError(f"checkpoint must be one of {list(CHECKPOINTS)}")
        # None lets Laya pick CUDA > MPS > CPU; on Apple Silicon MPS is ~2x faster with identical answers
        self.device = device or os.environ.get("LAYA_DEVICE") or None
        self._agent = None
        self._lock = threading.Lock()
        self.load_seconds: float | None = None

    @property
    def loaded(self) -> bool:
        return self._agent is not None

    def agent(self):
        with self._lock:
            if self._agent is None:
                from . import activity
                activity.record("model_loading", checkpoint=self.checkpoint)
                t0 = time.perf_counter()
                try:
                    path = ensure_downloaded(self.checkpoint)
                    import laya
                    self._agent = laya.load(str(path), device=self.device)
                except Exception as e:
                    activity.record("error", tool="load", error=f"{type(e).__name__}: {e}")
                    raise
                self.load_seconds = round(time.perf_counter() - t0, 2)
                activity.record("model_loaded", checkpoint=self.checkpoint, device=str(self._agent.device),
                                seconds=self.load_seconds)
            return self._agent

    def state_budget(self, state: Any, questions: dict) -> tuple[int, int]:
        """(state tokens, tokens available for state) for the tightest question."""
        from laya.common import build_sequence, serialize_state
        a = self.agent()
        max_len, head = a.cfg.get("max_len", 512), a.cfg.get("head_max_len", 192)
        room = min(max_len - len(build_sequence(a.tok, "", a._to_internal(q), max_len, head)[0])
                   for q in questions.values())
        used = len(a.tok(serialize_state(state), add_special_tokens=False)["input_ids"])
        return used, max(0, room)

    def predict(self, state: Any, questions: dict, profile: dict | None | str = "auto") -> dict:
        questions = normalize_questions(questions)
        if profile == "auto":
            profile = find_profile_for(questions, self.checkpoint)
        temps = (profile or {}).get("temperatures", {})
        t0 = time.perf_counter()
        raw = self.agent().predict(state, questions)
        latency = time.perf_counter() - t0
        answers = {}
        for qid, q in questions.items():
            p = raw_probs(raw["answers"][qid], q)
            if qid in temps:
                p = apply_temperature(p, temps[qid])
            answers[qid] = finalize(raw["answers"][qid], q, p, qid in temps)
        used, room = self.state_budget(state, questions)
        return {
            "answers": answers,
            "truncated": used > room,
            "state_tokens": used,
            "state_budget": room,
            "latency_ms": round(latency * 1000, 1),
            "checkpoint": self.checkpoint,
            "profile": (profile or {}).get("name"),
        }

    def status(self) -> dict:
        return {
            "checkpoint": self.checkpoint,
            "device": str(self._agent.device) if self._agent else (self.device or "auto"),
            "loaded": self.loaded,
            "load_seconds": self.load_seconds,
            "repo": REPO,
            "revision": REVISION,
            "models_dir": str(MODELS_DIR),
            "downloaded": {c: (MODELS_DIR / s / "model.safetensors" if s else MODELS_DIR / "model.safetensors").exists()
                           for c, s in CHECKPOINTS.items()},
            "profiles": list_profiles(),
            "max_options": MAX_OPTIONS,
        }
