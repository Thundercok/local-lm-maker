"""results/ snapshot (tool_lm.distill.snapshot) and the CPU reproduce targets (tool_lm.distill.reproduce)."""

import json
from pathlib import Path

import pytest

from tool_lm.distill import reproduce as R
from tool_lm.distill import snapshot as S


def _runs(tmp: Path) -> Path:
    runs = tmp / "runs"
    a = runs / "distill_s50_x"
    (a / "arms" / "n0_s1").mkdir(parents=True)
    (a / "RESULTS.md").write_text("# s50\n")
    (a / "test.frozen.jsonl").write_text('{"input": "a"}\n')
    (a / "arms" / "n0_s1" / "result.json").write_text("{}")
    (a / "arms" / "n0_s1" / "best.pt").write_bytes(b"\0" * 10)
    (a / "run.log").write_text("log")
    (a / "teacher_progress.jsonl").write_text("{}\n")
    (a / "raw").mkdir()
    (a / "raw" / "data.json").write_text("{}")
    (a / "z_copy.jsonl").write_text('{"input": "a"}\n')  # duplicate of test.frozen.jsonl
    p = runs / "distill_s12_real"
    p.mkdir()
    (p / "RESULTS.md").write_text("# private\n")
    (p / "real_test.frozen.jsonl").write_text('{"prompt": "secret"}\n')
    (runs / "distill_s99_running").mkdir()  # no RESULTS.md / report.json yet: skipped
    (runs / "distill_s99_running" / "x.json").write_text("{}")
    return runs


def test_build_keeps_evidence_and_leaves_out_the_rest(tmp_path):
    out = tmp_path / "results"
    man = S.build(_runs(tmp_path), out)
    kept = set(man["files"])
    assert {"distill_s50_x/RESULTS.md", "distill_s50_x/test.frozen.jsonl", "distill_s50_x/arms/n0_s1/result.json",
            "distill_s12_real/RESULTS.md"} == kept
    why = {k: v["reason"] for k, v in man["excluded"].items()}
    assert why["distill_s50_x/arms/n0_s1/best.pt"] == "checkpoint"
    assert why["distill_s50_x/raw/data.json"] == "raw download"
    assert why["distill_s12_real/real_test.frozen.jsonl"].startswith("private")
    assert "distill_s50_x/run.log" in why and "distill_s50_x/teacher_progress.jsonl" in why
    assert man["duplicates"] == {"distill_s50_x/z_copy.jsonl": "distill_s50_x/test.frozen.jsonl"}
    assert man["stages"] == ["distill_s12_real", "distill_s50_x"]
    assert not (out / "distill_s12_real" / "real_test.frozen.jsonl").exists()
    assert S.check(out) == []
    assert S.resolve("distill_s50_x/z_copy.jsonl", out) == out / "distill_s50_x/test.frozen.jsonl"
    (out / "distill_s50_x" / "RESULTS.md").write_text("edited")
    assert S.check(out) == ["distill_s50_x/RESULTS.md"]


def test_committed_snapshot_is_intact():
    if not (S.RESULTS / "MANIFEST.json").exists():
        pytest.skip("no results/ snapshot")
    assert S.check() == []
    man = json.loads((S.RESULTS / "MANIFEST.json").read_text())
    assert all(v["bytes"] <= S.MAX_BYTES for v in man["files"].values())
    assert not any(k.startswith(tuple(f"{s}/" for s in S.PRIVATE)) and k.endswith(".jsonl") for k in man["files"])


def test_reproduce_targets_point_at_committed_files():
    if not (S.RESULTS / "MANIFEST.json").exists():
        pytest.skip("no results/ snapshot")
    for rel in (R.VH, R.RULE_TRAIN, R.POOL, R.TEST_V3, R.MASSIVE):
        assert S.resolve(rel).exists(), rel
    for t in R.TARGETS.values():
        for s in R.SEEDS:
            assert S.resolve(t["seed_results"].format(seed=s)).exists()
        for test_rel, preds_rel in t["ensemble_checks"].values():
            assert S.resolve(test_rel).exists() and S.resolve(preds_rel).exists()
