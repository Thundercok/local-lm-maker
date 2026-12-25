"""Committed data splits: reproducibility, OOD capacity, and label consistency."""

import json
from collections import defaultdict
from pathlib import Path

import pytest

from tool_lm.data import generate as gen

V3 = Path(gen.DEFAULT_DATA_DIR)
SPLITS = ("train", "val", "test_id", "test_ood")


def test_default_generator_reproduces_committed_v3(tmp_path: Path):
    gen.generate_splits(tmp_path, seed=42)
    for name in (*SPLITS, "manifest"):
        ext = "json" if name == "manifest" else "jsonl"
        assert (tmp_path / f"{name}.{ext}").read_bytes() == (V3 / f"{name}.{ext}").read_bytes(), name


def test_ood_pool_supports_400(tmp_path: Path):
    manifest = gen.generate_splits(tmp_path, seed=42, n_test_ood=400)
    assert manifest["splits"]["test_ood"]["n"] == 400


def test_no_prompt_has_two_labels_across_splits():
    labels: dict[str, set[str]] = defaultdict(set)
    for name in SPLITS:
        for line in (V3 / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            labels[gen._normalize(row["input"])].add(row["target"])
    clashes = {k: v for k, v in labels.items() if len(v) > 1}
    assert not clashes


def test_turn_vs_file_edit_commands_do_not_share_phrasing():
    undo = " ".join(gen.COMMAND_PHRASES_ID["/undo"] + gen.COMMAND_PHRASES_OOD["/undo"])
    rewind = " ".join(gen.COMMAND_PHRASES_ID["/rewind"] + gen.COMMAND_PHRASES_OOD["/rewind"])
    assert "turn" not in undo
    assert "undo" not in rewind


def test_cli_refuses_to_overwrite_non_empty_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "keep.txt").write_text("x")
    monkeypatch.setattr("sys.argv", ["generate", "--out-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        gen.main()
    assert (tmp_path / "keep.txt").read_text() == "x"
