"""Unit tests for deterministic zero-leakage RAT dataset generation."""

import json
import re
from pathlib import Path

from tool_lm.data.generate import generate_splits
from tool_lm.data.schema import validate_tool_call


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_zero_leakage_and_all_targets_valid(tmp_path: Path):
    manifest = generate_splits(tmp_path, seed=7, n_train=200, n_val=50, n_test_id=50, n_test_ood=50)
    assert manifest["leakage_overlap"] == 0

    sets = {}
    for name in ("train", "val", "test_id", "test_ood"):
        rows = _load(tmp_path / f"{name}.jsonl")
        assert len(rows) > 0
        sets[name] = {_norm(r["input"]) for r in rows}
        for r in rows:
            res = validate_tool_call(r["target"])
            assert res.valid_schema, f"Invalid target in {name}: {r['target']} ({res.error})"

    names = list(sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not (sets[names[i]] & sets[names[j]]), f"Leakage between {names[i]} and {names[j]}"


def test_deterministic_with_same_seed(tmp_path: Path):
    d1 = tmp_path / "run1"
    d2 = tmp_path / "run2"
    generate_splits(d1, seed=123, n_train=80, n_val=20, n_test_id=20, n_test_ood=20)
    generate_splits(d2, seed=123, n_train=80, n_val=20, n_test_id=20, n_test_ood=20)
    for name in ("train.jsonl", "val.jsonl", "test_id.jsonl", "test_ood.jsonl"):
        assert (d1 / name).read_text(encoding="utf-8") == (d2 / name).read_text(encoding="utf-8")


def test_no_abstain_ablation(tmp_path: Path):
    generate_splits(tmp_path, seed=42, n_train=80, n_val=20, n_test_id=20, n_test_ood=20, include_abstain=False)
    for name in ("train", "val", "test_id", "test_ood"):
        for r in _load(tmp_path / f"{name}.jsonl"):
            assert json.loads(r["target"])["action"] != "abstain"
