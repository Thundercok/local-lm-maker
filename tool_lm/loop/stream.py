"""Seed selection and the simulated drifting work stream."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from tool_lm.data import generate as gen

BUCKETS: tuple[tuple[str, float], ...] = (
    ("route_local", 0.16),
    ("route_cheap", 0.14),
    ("route_routine", 0.16),
    ("route_complex", 0.14),
    ("command", 0.20),
    ("abstain", 0.20),
)
_SAMPLERS = {
    "route_local": gen._sample_route_local,
    "route_cheap": gen._sample_route_cheap,
    "route_routine": gen._sample_route_routine,
    "route_complex": gen._sample_route_complex,
    "command": gen._sample_command,
    "abstain": gen._sample_abstain,
}


def load_split(data_dir: str | Path, name: str) -> list[dict[str, Any]]:
    path = Path(data_dir) / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def select_seed(train_rows: list[dict[str, Any]], size: int, rng: random.Random) -> list[dict[str, Any]]:
    """Stratified onboarding seed: round-robin over (bucket, target) groups so every
    command / abstain reason / route type is represented before any repeats."""
    if size <= 0:
        return []
    if size >= len(train_rows):
        return list(train_rows)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in train_rows:
        groups[(r["bucket"], r["target"])].append(r)
    keys = sorted(groups)
    for k in keys:
        rng.shuffle(groups[k])
    rng.shuffle(keys)
    seed: list[dict[str, Any]] = []
    depth = 0
    while len(seed) < size:
        added = False
        for k in keys:
            if depth < len(groups[k]):
                seed.append(groups[k][depth])
                added = True
                if len(seed) == size:
                    break
        if not added:
            break
        depth += 1
    return seed


class WorkStream:
    """Requests arriving at the 'company'. Round r mixes in a growing share of new-domain
    (OOD-template) requests: p_new(r) = min(drift_max, drift_per_round * (r - 1)).

    Exact prompts of every evaluation split are never emitted. Repeats across rounds are
    allowed (real logs repeat), and the ground-truth target is attached for analysis only.
    """

    def __init__(self, exclude_prompts: set[str], rng: random.Random, drift_per_round: float, drift_max: float) -> None:
        self.exclude = exclude_prompts
        self.rng = rng
        self.drift_per_round = drift_per_round
        self.drift_max = drift_max

    def p_new(self, round_idx: int) -> float:
        return min(self.drift_max, self.drift_per_round * max(0, round_idx - 1))

    def _one(self, ood: bool) -> dict[str, Any] | None:
        names = [b for b, _ in BUCKETS]
        weights = [w for _, w in BUCKETS]
        for _ in range(200):
            bucket = self.rng.choices(names, weights=weights, k=1)[0]
            prompt, target = _SAMPLERS[bucket](self.rng, ood)
            if gen._normalize(prompt) not in self.exclude:
                return {"input": prompt, "target": target, "bucket": bucket, "domain": "new" if ood else "old"}
        return None

    def sample(self, round_idx: int, n: int) -> list[dict[str, Any]]:
        p = self.p_new(round_idx)
        rows: list[dict[str, Any]] = []
        while len(rows) < n:
            ood = self.rng.random() < p
            row = self._one(ood) or self._one(False)
            if row is None:
                raise RuntimeError("work stream could not produce a non-eval prompt")
            rows.append(row)
        return rows
