"""Simulated correctors for loop v0 (all offline, all on-device).

C1 outcome signal (RAT/exec log): did the decision work? Sometimes the user's follow-up
reveals the right slash command. Weak and noisy.
C2 teacher LLM (simulated): per item it either 'knows' the answer (prob = accuracy) or is
consistently wrong; sampled k times so self-agreement is meaningful.
C3 human oracle: always right, limited by a per-round budget.

Ground truth is only used to *simulate* these signals and to score them afterwards;
the learner never reads it directly.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from functools import lru_cache

from tool_lm.generate import all_valid_decisions


def _item_rng(salt: str, run_seed: int, text: str) -> random.Random:
    h = hashlib.sha256(f"{salt}|{run_seed}|{text}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


@lru_cache(maxsize=None)
def _near_misses(gold: str) -> tuple[str, ...]:
    g = json.loads(gold)
    candidates = [d for d in all_valid_decisions() if d != gold]
    near = [d for d in candidates if sum(json.loads(d)[k] != g[k] for k in g) == 1]
    return tuple(near or candidates)


def _wrong_label(gold: str, rng: random.Random) -> str:
    """A plausible wrong decision: change one field of the gold decision when possible."""
    pool = _near_misses(gold)
    return pool[rng.randrange(len(pool))]


@dataclass(frozen=True)
class Outcome:
    ok: bool  # execution looked successful
    label: str | None  # a label revealed by the user's follow-up, if any


class OutcomeSignal:
    def __init__(self, detect: float, false_alarm: float, label_rate: float, run_seed: int) -> None:
        self.detect, self.false_alarm, self.label_rate, self.run_seed = detect, false_alarm, label_rate, run_seed

    def __call__(self, prompt: str, pred: str, gold: str, round_idx: int) -> Outcome:
        rng = _item_rng(f"c1-{round_idx}", self.run_seed, prompt)
        if pred == gold:
            return Outcome(ok=rng.random() >= self.false_alarm, label=None)
        if rng.random() < self.detect:
            # failure seen; for slash commands the user often just runs the right one
            if json.loads(gold)["action"] == "command" and rng.random() < self.label_rate:
                return Outcome(ok=False, label=gold)
            return Outcome(ok=False, label=None)
        return Outcome(ok=True, label=None)  # error went unnoticed


class SimulatedTeacher:
    def __init__(self, accuracy: float, k: int, run_seed: int, sample_noise: float = 0.05) -> None:
        self.accuracy, self.k, self.run_seed, self.sample_noise = accuracy, k, run_seed, sample_noise

    def samples(self, prompt: str, gold: str, round_idx: int) -> list[str]:
        item = _item_rng("c2-item", self.run_seed, prompt)  # same competence every time it sees this prompt
        knows = item.random() < self.accuracy
        fixed_wrong = _wrong_label(gold, item)
        draw = _item_rng(f"c2-draw-{round_idx}", self.run_seed, prompt)
        out = []
        for _ in range(self.k):
            if knows:
                out.append(gold if draw.random() >= self.sample_noise else _wrong_label(gold, draw))
            else:
                out.append(fixed_wrong if draw.random() < 0.7 else _wrong_label(gold, draw))
        return out


class HumanOracle:
    def __init__(self) -> None:
        self.used = 0

    def label(self, gold: str) -> str:
        self.used += 1
        return gold
