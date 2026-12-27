"""Loop v0: batched decoding parity, seed/stream invariants, correctors, end-to-end smoke."""

import json
import random
from pathlib import Path

import torch

from tool_lm.data.generate import DEFAULT_DATA_DIR, _normalize
from tool_lm.data.schema import ABSTAIN_REASONS, SLASH_COMMANDS
from tool_lm.generate import generate_one
from tool_lm.loop.correctors import HumanOracle, OutcomeSignal, SimulatedTeacher
from tool_lm.loop.decode import decode_batch
from tool_lm.loop.run import LoopConfig, correct_round, gate_decision, run
from tool_lm.loop.stream import WorkStream, load_split, select_seed
from tool_lm.model.tokenizer import CharTokenizer
from tool_lm.model.transformer import ModelConfig, ToolTransformer

CPU = torch.device("cpu")


def test_batched_decode_matches_generate_one():
    tok = CharTokenizer()
    torch.manual_seed(3)
    model = ToolTransformer(ModelConfig.from_preset("tiny", vocab_size=tok.vocab_size, max_seq_len=128)).eval()
    prompts = ["show diff", "fix it", "sửa lỗi này", "q" * 250, "refactor the cache layer"]
    batch = decode_batch(model, tok, prompts, device=CPU, batch_size=2)
    for p, d in zip(prompts, batch):
        ref = generate_one(model, tok, p, device=CPU, constrain_json=True)
        assert d.text == ref.raw_text
        assert 0.0 < d.min_prob <= 1.0 and d.n_branches >= 3


def test_seed_is_stratified_and_deterministic():
    train = load_split(DEFAULT_DATA_DIR, "train")
    a = select_seed(train, 300, random.Random(0))
    b = select_seed(train, 300, random.Random(0))
    assert a == b and len(a) == 300
    targets = [json.loads(r["target"]) for r in a]
    assert {t["command"] for t in targets if t["command"]} == set(SLASH_COMMANDS)
    assert {t["reason"] for t in targets if t["reason"]} == set(ABSTAIN_REASONS)
    assert select_seed(train, 0, random.Random(0)) == []


def test_stream_never_emits_eval_prompts_and_drifts():
    exclude = {_normalize(r["input"]) for n in ("val", "test_id", "test_ood") for r in load_split(DEFAULT_DATA_DIR, n)}
    ws = WorkStream(exclude, random.Random(1), drift_per_round=0.2, drift_max=0.6)
    assert ws.p_new(1) == 0.0 and ws.p_new(4) == 0.6 and ws.p_new(9) == 0.6
    rows = ws.sample(4, 300)
    assert all(_normalize(r["input"]) not in exclude for r in rows)
    assert 0.4 < sum(r["domain"] == "new" for r in rows) / len(rows) < 0.8


def test_correctors_behave():
    gold = '{"action":"command","tier":"light","lane":"local","command":"/diff","reason":null}'
    assert SimulatedTeacher(1.0, 3, 0, sample_noise=0.0).samples("show diff", gold, 1) == [gold] * 3
    bad = SimulatedTeacher(0.0, 3, 0).samples("show diff", gold, 1)
    assert gold not in bad
    c1 = OutcomeSignal(detect=1.0, false_alarm=0.0, label_rate=1.0, run_seed=0)
    assert c1("show diff", gold, gold, 1).ok
    wrong = c1("show diff", bad[0], gold, 1)
    assert not wrong.ok and wrong.label == gold
    h = HumanOracle()
    assert h.label(gold) == gold and h.used == 1


def test_oracle_and_static_modes():
    items = [{"input": "show diff", "target": "x"}, {"input": "show log", "target": "y"}]
    common = dict(rng=random.Random(0), c1=OutcomeSignal(0.7, 0.05, 0.3, 0), teacher=SimulatedTeacher(0.9, 3, 0),
                  budget=0, audit_state={"audited": 0, "teacher_right": 0})
    acc, st = correct_round(LoopConfig(mode="oracle"), items, [None, None], 1, human=HumanOracle(), **common)
    assert [a["target"] for a in acc] == ["x", "y"] and st["human_used"] == 2
    acc, st = correct_round(LoopConfig(mode="static"), items, [None, None], 1, human=HumanOracle(), **common)
    assert acc == [] and st["human_used"] == 0


def test_end_to_end_smoke(tmp_path: Path):
    cfg = LoopConfig(rounds=1, stream_per_round=24, seed_size=40, seed_min_steps=5, seed_epochs=1,
                     update_steps=5, report_limit=10, threads=2)
    log = run(cfg, tmp_path)
    assert [r["round"] for r in log] == [0, 1]
    assert (tmp_path / "champion.pt").exists()
    lines = (tmp_path / "rounds.jsonl").read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[1])["accepted"] >= 0
    # both test scores, under names that say what they measure for the loop (TL-01)
    assert all(isinstance(r["test_heldout_exact"], float) and isinstance(r["test_new_domain_exact"], float) for r in log)
    assert all("test_ood_exact" not in r for r in log)


def test_data_dir_without_heldout_split_reports_none(tmp_path: Path):
    import shutil
    data = tmp_path / "data"
    data.mkdir()
    for n in ("train", "val", "test_id", "test_ood"):
        shutil.copy(Path(DEFAULT_DATA_DIR) / f"{n}.jsonl", data / f"{n}.jsonl")
    cfg = LoopConfig(rounds=1, stream_per_round=8, seed_size=20, seed_min_steps=2, seed_epochs=1,
                     update_steps=2, report_limit=5, threads=1, data_dir=str(data))
    log = run(cfg, tmp_path / "out")
    assert [r["test_heldout_exact"] for r in log] == [None, None]


def test_gate_anchor_matches_v0_rule():
    kw = dict(new_share=0.6, max_drop_pp=1.0, floor_pp=5.0)
    # the seed-1000 round-8 case from loop_v0: val -7pp, recent +41.7pp -> v0 rolls back
    assert not gate_decision("anchor", champ_anchor=89.33, cand_anchor=82.33, champ_recent=16.67, cand_recent=58.33, **kw)[0]
    assert gate_decision("anchor", champ_anchor=89.33, cand_anchor=88.5, champ_recent=None, cand_recent=None, **kw)[0]


def test_gate_work_mix_weights_current_traffic_and_keeps_a_floor():
    kw = dict(max_drop_pp=1.0, floor_pp=5.0)
    ok, info = gate_decision("work_mix", champ_anchor=89.33, cand_anchor=86.67, champ_recent=44.44, cand_recent=55.56,
                             new_share=0.5, **kw)
    assert ok and info["candidate_mix"] > info["champion_mix"]
    # same gain, but val falls past the floor -> rolled back
    assert not gate_decision("work_mix", champ_anchor=89.33, cand_anchor=82.33, champ_recent=16.67, cand_recent=58.33,
                             new_share=0.6, **kw)[0]
    # no new-domain traffic -> it is the anchor rule on val alone
    assert not gate_decision("work_mix", champ_anchor=80.0, cand_anchor=78.5, champ_recent=10.0, cand_recent=90.0,
                             new_share=0.0, **kw)[0]
    # no recent labels -> falls back to the v0 rule
    assert gate_decision("work_mix", champ_anchor=80.0, cand_anchor=79.5, champ_recent=None, cand_recent=None,
                         new_share=0.5, **kw)[0]


def test_end_to_end_smoke_work_mix(tmp_path: Path):
    cfg = LoopConfig(rounds=2, stream_per_round=24, seed_size=40, seed_min_steps=5, seed_epochs=1,
                     update_steps=5, report_limit=10, threads=2, gate="work_mix", recent_window=2)
    log = run(cfg, tmp_path)
    assert [r["round"] for r in log] == [0, 1, 2]
    assert all(r["gate"] == "work_mix" for r in log[1:])
    assert log[2]["recent_n"] >= log[1]["recent_n"]
