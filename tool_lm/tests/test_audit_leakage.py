"""Audit: train vs eval leakage on the committed splits, and the loop work stream vs test_ood / test_heldout.

Host-runnable without torch except the last test (importorskip).
"""

import hashlib
import json
import random
from pathlib import Path

import pytest

from tool_lm.data import generate as gen
from tool_lm.loop.stream import WorkStream, load_split

V3 = Path(gen.DEFAULT_DATA_DIR)
EVAL = ("val", "test_id", "test_ood")


def _h(text: str) -> str:
    return hashlib.sha256(gen._normalize(text).encode("utf-8")).hexdigest()


def _words(text: str) -> frozenset[str]:
    return frozenset(gen._normalize(text).split())


def _jacc(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def _near(targets, pool, thr: float) -> int:
    pool = list(pool)
    return sum(any(_jacc(t, p) >= thr for p in pool) for t in targets)


def test_train_and_eval_splits_share_no_normalized_prompt_hash():
    hashes = {n: {_h(r["input"]) for r in load_split(V3, n)} for n in ("train", *EVAL)}
    for i, a in enumerate(hashes):
        for b in list(hashes)[i + 1:]:
            assert not hashes[a] & hashes[b], f"{a} vs {b}: {len(hashes[a] & hashes[b])} shared sha256"


def test_test_ood_is_far_from_train_at_word_level():
    """The OOD claim for the plain (non-loop) setting: few test_ood prompts have a train neighbour."""
    train = [_words(r["input"]) for r in load_split(V3, "train")]
    ood = [_words(r["input"]) for r in load_split(V3, "test_ood")]
    assert _near(ood, train, 0.5) <= 0.10 * len(ood)


def _stream_vs(split: str) -> tuple[int, int, int]:
    """(n, prompts of `split` with a J>=0.5 neighbour in train, ... in the loop stream after 8 default rounds)."""
    splits = {n: load_split(V3, n) for n in ("train", *EVAL)}
    exclude = {gen._normalize(r["input"]) for n in EVAL for r in splits[n]}
    ws = WorkStream(exclude, random.Random(0), 0.15, 0.6)  # LoopConfig defaults
    stream = [it for r in range(1, 9) for it in ws.sample(r, 200)]
    target = [_words(r["input"]) for r in load_split(V3, split)]
    via_train = _near(target, (_words(r["input"]) for r in splits["train"]), 0.5)
    via_stream = _near(target, {_words(it["input"]) for it in stream}, 0.5)
    print(json.dumps({split: len(target), "neighbour_in_train": via_train, "neighbour_in_stream": via_stream}))
    return len(target), via_train, via_stream


def test_loop_stream_does_not_turn_test_heldout_into_in_distribution():
    """TL-01 fix: the loop's held-out split keeps the OOD property under the stream (the criterion the
    old xfail test applied to test_ood)."""
    n, via_train, via_stream = _stream_vs("test_heldout")
    assert via_stream <= via_train + 0.05 * n, (
        f"{via_stream}/{n} test_heldout prompts have a J>=0.5 neighbour in the loop stream vs {via_train} in train")


def test_test_ood_is_new_domain_not_ood_for_the_loop():
    """Why the loop reports test_ood.jsonl as test_new_domain: the stream's new-domain requests come from
    the same OOD samplers, so most of its prompts get a close neighbour in the stream (TL-01)."""
    n, via_train, via_stream = _stream_vs("test_ood")
    assert via_stream > via_train + 0.05 * n


def test_loop_modes_see_the_same_work_stream(tmp_path: Path, monkeypatch):
    """Paired comparison across modes needs identical streams for the same seed (finding TL-02)."""
    pytest.importorskip("torch")
    from tool_lm.loop import run as R

    seen: dict[str, list[list[str]]] = {}
    orig = WorkStream.sample  # capture once: a second spy must not wrap the first

    def spy(mode):
        def sample(self, round_idx, n):
            rows = orig(self, round_idx, n)
            seen.setdefault(mode, []).append([r["input"] for r in rows])
            return rows
        return sample

    for mode in ("loop", "teacher_only"):
        monkeypatch.setattr(R.WorkStream, "sample", spy(mode))
        cfg = R.LoopConfig(mode=mode, seed=0, seed_size=40, seed_epochs=1, seed_min_steps=2, rounds=3,
                           stream_per_round=20, update_steps=2, report_limit=10, threads=1)
        R.run(cfg, tmp_path / mode)
    assert seen["loop"] == seen["teacher_only"]
