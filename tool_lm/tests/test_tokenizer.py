"""Unit tests for CharTokenizer."""

from pathlib import Path

from tool_lm.model.tokenizer import SPECIAL_TOKENS, CharTokenizer


def test_special_tokens_and_round_trip():
    tok = CharTokenizer()
    for s in SPECIAL_TOKENS:
        assert s in tok.stoi
    sample = '{"action":"command","tier":"light","lane":"local","command":"/diff","reason":null}'
    ids = tok.encode(sample)
    assert tok.decode(ids) == sample


def test_encode_example_prompt_boundary():
    tok = CharTokenizer()
    req = "show diff"
    target = '{"action":"command","tier":"light","lane":"local","command":"/diff","reason":null}'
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


def test_vietnamese_has_no_unk_and_is_nfc_normalized():
    import unicodedata

    tok = CharTokenizer()
    text = "sửa lỗi trong file này, Đà Nẵng"
    ids = tok.encode(text)
    assert tok.unk_id not in ids
    assert tok.decode(ids) == text
    decomposed = unicodedata.normalize("NFD", text)
    assert decomposed != text
    assert tok.encode(decomposed) == ids


def test_old_ascii_vocab_still_loads(tmp_path: Path):
    import json

    from tool_lm.model.tokenizer import PRINTABLE_ASCII

    path = tmp_path / "old.json"
    path.write_text(json.dumps({"type": "char", "tokens": list(SPECIAL_TOKENS) + list(PRINTABLE_ASCII)}))
    old = CharTokenizer.load(path)
    assert old.vocab_size == len(SPECIAL_TOKENS) + len(PRINTABLE_ASCII)
    assert old.encode("hi") == CharTokenizer().encode("hi")
