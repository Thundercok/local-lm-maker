"""Held-out OOD split for the loop (TL-01): reproducible, valid labels, disjoint from the work stream."""

import json
from pathlib import Path

from tool_lm.data import generate as gen
from tool_lm.data import heldout as H
from tool_lm.data.schema import ABSTAIN_REASONS, SLASH_COMMANDS, validate_tool_call
from tool_lm.loop.stream import load_split

V3 = Path(gen.DEFAULT_DATA_DIR)
COMMITTED = ("train", "val", "test_id", "test_ood")


def _committed_heldout() -> list[dict]:
    return load_split(V3, H.HELDOUT_SPLIT)


def test_generator_reproduces_committed_heldout_split():
    exclude = {gen._normalize(r["input"]) for n in COMMITTED for r in load_split(V3, n)}
    rows = H.generate_heldout(300, H.HELDOUT_SEED, exclude)
    assert rows == _committed_heldout()
    manifest = json.loads((V3 / f"{H.HELDOUT_SPLIT}.manifest.json").read_text(encoding="utf-8"))
    assert manifest["seed"] == H.HELDOUT_SEED and manifest["n"] == len(rows) == 300


def test_heldout_labels_are_valid_and_cover_every_command_and_reason():
    rows = _committed_heldout()
    parsed = [validate_tool_call(r["target"]) for r in rows]
    assert all(p.valid_schema for p in parsed)
    assert {p.parsed["command"] for p in parsed if p.parsed["command"]} == set(SLASH_COMMANDS)
    assert {p.parsed["reason"] for p in parsed if p.parsed["reason"]} == set(ABSTAIN_REASONS)
    assert {r["bucket"] for r in rows} == {b for b, _, _ in H.BUILDERS}


def test_heldout_is_disjoint_from_train_and_the_loop_stream():
    """The automated disjointness check: pools, exact prompts, and word-level neighbours."""
    rep = H.disjointness_report(_committed_heldout(), V3, stream_seeds=(0, 1, 2))
    print(json.dumps(rep))
    assert rep["pool_overlap"] == [], rep["pool_overlap"]
    assert all(v == 0 for v in rep["exact_overlap"].values()), rep["exact_overlap"]
    assert rep["neighbour_in_train"] == 0
    assert rep["neighbour_in_stream"] <= 0.01 * rep["n"]
    assert rep["neighbour_in_test_ood"] == 0


def test_disjointness_check_catches_a_leaked_pool_value(monkeypatch):
    """The pool check is not vacuous: reusing one OOD file in the held-out pools is reported."""
    monkeypatch.setattr(H, "HO_FILES", H.HO_FILES + (gen.OOD_FILES[0],))
    rep = H.disjointness_report(_committed_heldout()[:5], V3, stream_seeds=(0,))
    assert rep["pool_overlap"] == [gen._normalize(gen.OOD_FILES[0])]
