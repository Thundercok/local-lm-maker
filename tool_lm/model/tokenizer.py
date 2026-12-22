"""Character-level tokenizer with a clean interface swappable for BPE later."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Protocol, runtime_checkable

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
USER_TOKEN = "<user>"
SEP_TOKEN = "<sep>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"

SPECIAL_TOKENS: tuple[str, ...] = (
    PAD_TOKEN,
    BOS_TOKEN,
    USER_TOKEN,
    SEP_TOKEN,
    EOS_TOKEN,
    UNK_TOKEN,
)

# Printable ASCII 32 (' ') through 126 ('~') covers JSON syntax, digits, letters, and punctuation.
PRINTABLE_ASCII: tuple[str, ...] = tuple(chr(c) for c in range(32, 127))


def _vietnamese_letters() -> tuple[str, ...]:
    """Precomposed (NFC) Vietnamese letters that are not already printable ASCII.

    12 base vowels x 6 tones (incl. no tone), upper and lower case, plus d-stroke.
    """
    bases = "a\u0103\u00e2e\u00eaio\u00f4\u01a1u\u01b0y"  # a ă â e ê i o ô ơ u ư y
    tones = ("", "\u0300", "\u0301", "\u0309", "\u0303", "\u0323")  # none, grave, acute, hook, tilde, dot
    out: list[str] = []
    for base in bases:
        for tone in tones:
            lower = unicodedata.normalize("NFC", base + tone)
            for ch in (lower, lower.upper()):
                if len(ch) == 1 and ch not in PRINTABLE_ASCII and ch not in out:
                    out.append(ch)
    for ch in ("\u0111", "\u0110"):  # đ Đ
        out.append(ch)
    return tuple(out)


VIETNAMESE_LETTERS: tuple[str, ...] = _vietnamese_letters()


@runtime_checkable
class TokenizerProtocol(Protocol):
    @property
    def vocab_size(self) -> int: ...
    @property
    def pad_id(self) -> int: ...
    @property
    def bos_id(self) -> int: ...
    @property
    def user_id(self) -> int: ...
    @property
    def sep_id(self) -> int: ...
    @property
    def eos_id(self) -> int: ...
    @property
    def unk_id(self) -> int: ...

    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: list[int], skip_special: bool = False) -> str: ...
    def encode_prompt(self, request: str) -> list[int]: ...
    def encode_example(self, request: str, target_json: str) -> tuple[list[int], int]: ...
    def save(self, path: str | Path) -> None: ...


class CharTokenizer:
    """Deterministic character-level tokenizer over printable ASCII, Vietnamese letters and special tokens.

    Input is NFC-normalized before lookup so decomposed Vietnamese (base + combining
    mark) maps to the same precomposed id. Older checkpoints keep their own saved
    ``tokenizer.json`` vocabulary, so extending the default vocab does not change them.
    """

    def __init__(self, tokens: list[str] | None = None) -> None:
        if tokens is None:
            tokens = list(SPECIAL_TOKENS) + list(PRINTABLE_ASCII) + list(VIETNAMESE_LETTERS)
        self.itos: list[str] = list(tokens)
        self.stoi: dict[str, int] = {tok: i for i, tok in enumerate(self.itos)}
        for tok in SPECIAL_TOKENS:
            if tok not in self.stoi:
                raise ValueError(f"Missing required special token: {tok}")
        self._special_ids = {self.stoi[tok] for tok in SPECIAL_TOKENS}

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.stoi[BOS_TOKEN]

    @property
    def user_id(self) -> int:
        return self.stoi[USER_TOKEN]

    @property
    def sep_id(self) -> int:
        return self.stoi[SEP_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.stoi[EOS_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.stoi[UNK_TOKEN]

    def encode(self, text: str) -> list[int]:
        unk = self.unk_id
        stoi = self.stoi
        return [stoi.get(ch, unk) for ch in unicodedata.normalize("NFC", text)]

    def decode(self, ids: list[int], skip_special: bool = False) -> str:
        out: list[str] = []
        itos = self.itos
        special_ids = self._special_ids
        for i in ids:
            if skip_special and i in special_ids:
                continue
            if 0 <= i < len(itos):
                out.append(itos[i])
            else:
                out.append(UNK_TOKEN)
        return "".join(out)

    def encode_prompt(self, request: str) -> list[int]:
        """Encode `<bos><user>{request}<sep>`."""
        return [self.bos_id, self.user_id, *self.encode(request), self.sep_id]

    def encode_example(self, request: str, target_json: str) -> tuple[list[int], int]:
        """Encode `<bos><user>{request}<sep>{target_json}<eos>`.

        Returns ``(token_ids, prompt_len)`` where ``token_ids[prompt_len:]`` is
        ``{target_json}<eos>``.
        """
        prompt = self.encode_prompt(request)
        target = [*self.encode(target_json), self.eos_id]
        return prompt + target, len(prompt)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"type": "char", "tokens": self.itos}
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("type") != "char":
            raise ValueError(f"Unsupported tokenizer type: {data.get('type')!r}")
        return cls(tokens=data["tokens"])
