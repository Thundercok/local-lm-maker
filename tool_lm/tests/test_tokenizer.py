"""Unit tests for CharTokenizer."""

from pathlib import Path

from tool_lm.model.tokenizer import SPECIAL_TOKENS, CharTokenizer


def test_special_tokens_and_round_trip():
    tok = CharTokenizer()
    for s in SPECIAL_TOKENS:
        assert s in tok.stoi
    sample = '{"tool":"read_file","args":{"path":"src/main.py","start_line":1,"end_line":null}}'
    ids = tok.encode(sample)
    assert tok.decode(ids) == sample


def test_encode_example_prompt_boundary():
    tok = CharTokenizer()
    req = "open src/main.py"
    target = '{"tool":"read_file","args":{"path":"src/main.py","start_line":null,"end_line":null}}'
    ids, prompt_len = tok.encode_example(req, target)
    assert ids[0] == tok.bos_id
    assert ids[1] == tok.user_id
    assert ids[prompt_len - 1] == tok.sep_id
    assert ids[-1] == tok.eos_id
    assert tok.decode(ids[prompt_len:-1]) == target


def test_unknown_char_maps_to_unk():
    tok = CharTokenizer()
    ids = tok.encode("ok \u2603")
    assert ids[-1] == tok.unk_id


def test_save_and_load_round_trip(tmp_path: Path):
    tok = CharTokenizer()
    path = tmp_path / "tok.json"
    tok.save(path)
    loaded = CharTokenizer.load(path)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.itos == tok.itos
    assert loaded.encode("hello") == tok.encode("hello")
