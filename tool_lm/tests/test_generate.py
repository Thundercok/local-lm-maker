"""Decoding tests: schema-constrained output and prompt truncation (random-init model, CPU)."""

import torch

from tool_lm.data.schema import validate_tool_call
from tool_lm.generate import MAX_DECISION_CHARS, all_valid_decisions, fit_prompt_ids, generate_one
from tool_lm.model.tokenizer import CharTokenizer
from tool_lm.model.transformer import ModelConfig, ToolTransformer

PROMPTS = (
    "show diff",
    "refactor the auth middleware across the repo",
    "fix it",
    "sửa lỗi trong file này",
    "x" * 300,
)


def _model(tok: CharTokenizer, seed: int) -> ToolTransformer:
    torch.manual_seed(seed)
    return ToolTransformer(ModelConfig.from_preset("tiny", vocab_size=tok.vocab_size, max_seq_len=128)).eval()


def test_valid_decision_set_is_complete_and_valid():
    decisions = all_valid_decisions()
    # route: 3 tiers x 4 lanes; command: 3 x 4 x 30; abstain: 3 tiers x escalate x 4 reasons
    assert len(decisions) == 12 + 360 + 12
    assert all(validate_tool_call(d).valid_schema for d in decisions)
    assert MAX_DECISION_CHARS == max(len(d) for d in decisions)


def test_fit_prompt_keeps_sep_and_reserves_output_room():
    tok = CharTokenizer()
    reserve = MAX_DECISION_CHARS + 1
    ids, truncated = fit_prompt_ids(tok, "y" * 1000, max_ctx=128, reserve=reserve)
    assert truncated
    assert ids[0] == tok.bos_id and ids[1] == tok.user_id and ids[-1] == tok.sep_id
    assert len(ids) + reserve <= 128
    short, truncated_short = fit_prompt_ids(tok, "show diff", max_ctx=128, reserve=reserve)
    assert not truncated_short
    assert short == tok.encode_prompt("show diff")


def test_constrained_decoding_always_schema_valid():
    tok = CharTokenizer()
    for seed in (0, 1, 2):
        model = _model(tok, seed)
        for prompt in PROMPTS:
            res = generate_one(model, tok, prompt, device=torch.device("cpu"), constrain_json=True)
            assert res.valid_json and res.valid_schema, (seed, prompt, res.raw_text, res.schema_error)
            assert res.raw_text in all_valid_decisions()


def test_long_prompt_still_generates_full_decision():
    tok = CharTokenizer()
    model = _model(tok, 0)
    res = generate_one(model, tok, "z" * 300, device=torch.device("cpu"), constrain_json=True)
    assert res.prompt_truncated
    assert res.num_tokens > 1
    assert res.valid_schema
