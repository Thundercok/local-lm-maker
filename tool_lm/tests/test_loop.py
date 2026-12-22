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
from tool_lm.loop.run import LoopConfig, correct_round, run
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
