"""Stage 17 students for task 2: copy slot values from the request instead of generating them.

SpanBiLSTM: from-scratch char+word BiLSTM encoder (no pretrained weights). Two heads:
  - tool/abstain classifier (13 labels) on max+mean pooled states;
  - per-token BIO slot tagger (B-/I- per slot, O).
  Values are copied verbatim from the tagged spans (t2_spec.decode_spans) and assembled with no repair.
RichLinearToolSlot: stage-16 linear pipeline with a wider tagger context (window +-3, neighbour shapes).
"""

from __future__ import annotations

import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from tool_lm.distill import t2_spec as S
from tool_lm.distill import t2_students as T


def _rows_xy(rows: list[dict]) -> list[tuple[list[str], str, list[str]] | None]:
    """(tokens, label, tags) per row; None when a slot value cannot be aligned to whole tokens."""
    out = []
    for r in rows:
        o = json.loads(r["target"])
        toks = [t[0] for t in S.tokens(r["input"])]
        tags = ["O"] * len(toks) if o["tool"] == "abstain" else S.align(r["input"], o["args"])
        out.append(None if tags is None or not toks else (toks, S.label_of(o), tags))
    return out


# ---------------------------------------------------------------- rich linear reference
_BASE_FEATS = T.tok_feats


def rich_feats(toks: list[str], i: int) -> list[str]:
    f = _BASE_FEATS(toks, i)
    for d in (-3, 3):
        j = i + d
        f.append(f"w{d:+d}:" + (toks[j].lower() if 0 <= j < len(toks) else "<pad>"))
    for d in (-2, -1, 1, 2):
        j = i + d
        f.append(f"sh{d:+d}:" + (T._shape(toks[j]) if 0 <= j < len(toks) else "<pad>"))
    for j in range(i + 1, min(len(toks), i + 5)):  # bag of the next 4 words
        f.append("next:" + toks[j].lower())
    return f


class RichLinearToolSlot(T.LinearToolSlot):
    def fit(self, train: list[dict], val: list[dict], wds: tuple[float, ...] = (1e-5, 1e-4, 1e-3)) -> "RichLinearToolSlot":
        orig = T.tok_feats
        T.tok_feats = rich_feats
        try:
            super().fit(train, val, wds)
        finally:
            T.tok_feats = orig
        return self

    def predict(self, texts: list[str]) -> list[str]:
        orig = T.tok_feats
        T.tok_feats = rich_feats
        try:
            return super().predict(texts)
        finally:
            T.tok_feats = orig

    def info(self) -> dict[str, Any]:
        return {**super().info(), "family": "linear_rich"}


# ---------------------------------------------------------------- char+word BiLSTM span model
CHARS = [chr(c) for c in range(32, 127)]


class Net(nn.Module):
    def __init__(self, n_words: int, n_labels: int, n_tags: int, wdim: int, cdim: int, chid: int, hid: int, layers: int, drop: float) -> None:
        super().__init__()
        self.wemb = nn.Embedding(n_words, wdim, padding_idx=0)
        self.cemb = nn.Embedding(len(CHARS) + 2, cdim, padding_idx=0)
        self.clstm = nn.LSTM(cdim, chid, batch_first=True, bidirectional=True)
        self.lstm = nn.LSTM(wdim + 2 * chid, hid, num_layers=layers, batch_first=True, bidirectional=True, dropout=drop if layers > 1 else 0)
        self.drop = nn.Dropout(drop)
        self.cls = nn.Linear(4 * hid, n_labels)
        self.tag = nn.Linear(2 * hid, n_tags)

    def forward(self, w: torch.Tensor, c: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, C = c.shape
        ce = self.cemb(c.view(B * L, C))
        lens = (c.view(B * L, C) > 0).sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(ce, lens, batch_first=True, enforce_sorted=False)
        _, (h, _) = self.clstm(packed)
        cvec = torch.cat([h[0], h[1]], -1).view(B, L, -1)
        x = self.drop(torch.cat([self.wemb(w), cvec], -1))
        packed = nn.utils.rnn.pack_padded_sequence(x, mask.sum(1).cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=L)
        out = self.drop(out)
        m = mask.unsqueeze(-1)
        mx = out.masked_fill(~m, -1e4).max(1).values
        mean = (out * m).sum(1) / m.sum(1).clamp(min=1)
        return self.cls(torch.cat([mx, mean], -1)), self.tag(out)


class SpanBiLSTM:
    def __init__(self, seed: int = 42, hid: int = 128, layers: int = 2, wdim: int = 64, cdim: int = 32, chid: int = 48,
                 drop: float = 0.3, word_drop: float = 0.25, lr: float = 2e-3, epochs: int = 40, batch: int = 32, patience: int = 6,
                 mask_abstain_tags: bool = False) -> None:
        self.cfg = dict(seed=seed, hid=hid, layers=layers, wdim=wdim, cdim=cdim, chid=chid, drop=drop, word_drop=word_drop, lr=lr,
                        epochs=epochs, batch=batch, patience=patience, mask_abstain_tags=mask_abstain_tags)
        torch.set_num_threads(4)

    def _tensors(self, seqs: list[list[str]], word_drop: float = 0.0, rng: random.Random | None = None) -> tuple[torch.Tensor, ...]:
        L = max(len(s) for s in seqs)
        C = min(24, max(len(t) for s in seqs for t in s))
        w = torch.zeros(len(seqs), L, dtype=torch.long)
        c = torch.zeros(len(seqs), L, C, dtype=torch.long)
        for i, s in enumerate(seqs):
            for j, t in enumerate(s):
                wid = self.wv.get(t.lower(), 1)
                if word_drop and rng.random() < word_drop:
                    wid = 1
                w[i, j] = wid
                for k, ch in enumerate(t[:C]):
                    c[i, j, k] = self.cv.get(ch, 1)
        mask = torch.zeros(len(seqs), L, dtype=torch.bool)
        for i, s in enumerate(seqs):
            mask[i, : len(s)] = True
        return w, c, mask

    def fit(self, train: list[dict], val: list[dict], out: Path | None = None) -> "SpanBiLSTM":
        cfg = self.cfg
        torch.manual_seed(cfg["seed"])
        rng = random.Random(cfg["seed"])
        data = [x for x in _rows_xy(train) if x]
        self.n_rows = len(data)
        self.wv = {"<pad>": 0, "<unk>": 1}
        for toks, _, _ in data:
            for t in toks:
                self.wv.setdefault(t.lower(), len(self.wv))
        self.cv = {ch: i + 2 for i, ch in enumerate(CHARS)}
        self.labels = list(S.LABELS)
        self.tags = ["O"] + [f"{p}-{s}" for s in S.SLOTS for p in "BI"]
        Li, Ti = {l: i for i, l in enumerate(self.labels)}, {t: i for i, t in enumerate(self.tags)}
        self.net = Net(len(self.wv), len(self.labels), len(self.tags), cfg["wdim"], cfg["cdim"], cfg["chid"], cfg["hid"], cfg["layers"], cfg["drop"])
        opt = torch.optim.Adam(self.net.parameters(), lr=cfg["lr"])
        best, bad, self.curve, t0 = (-1.0, None, 0), 0, [], time.time()
        for ep in range(cfg["epochs"]):
            self.net.train()
            idx = list(range(len(data)))
            rng.shuffle(idx)
            for b in range(0, len(idx), cfg["batch"]):
                bt = [data[i] for i in idx[b : b + cfg["batch"]]]
                w, c, mask = self._tensors([x[0] for x in bt], cfg["word_drop"], rng)
                y = torch.tensor([Li[x[1]] for x in bt])
                yt = torch.full(mask.shape, -100, dtype=torch.long)
                for i, x in enumerate(bt):
                    if cfg["mask_abstain_tags"] and x[1].startswith("abstain"):
                        continue
                    yt[i, : len(x[2])] = torch.tensor([Ti[t] for t in x[2]])
                lc, lt = self.net(w, c, mask)
                loss = F.cross_entropy(lc, y) + F.cross_entropy(lt.reshape(-1, len(self.tags)), yt.reshape(-1), ignore_index=-100)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                opt.step()
            acc = sum(json.loads(p) == json.loads(r["target"]) for p, r in zip(self.predict([r["input"] for r in val]), val)) / len(val)
            self.curve.append(round(100 * acc, 2))
            if acc > best[0]:
                best, bad = (acc, {k: v.clone() for k, v in self.net.state_dict().items()}, ep + 1), 0
            else:
                bad += 1
                if bad >= cfg["patience"]:
                    break
        self.val_exact, self.best_epoch, self.fit_s = best[0], best[2], time.time() - t0
        self.net.load_state_dict(best[1])
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            torch.save({"state": best[1], "cfg": cfg, "wv": self.wv, "best_epoch": self.best_epoch}, out / "best.pt")
        return self

    @torch.no_grad()
    def predict(self, texts: list[str], batch: int = 256) -> list[str]:
        self.net.eval()
        out = []
        for b in range(0, len(texts), batch):
            ch = texts[b : b + batch]
            seqs = [[t[0] for t in S.tokens(x)] or ["?"] for x in ch]
            w, c, mask = self._tensors(seqs)
            lc, lt = self.net(w, c, mask)
            labs = lc.argmax(-1).tolist()
            tg = lt.argmax(-1).tolist()
            for k, x in enumerate(ch):
                n = len(S.tokens(x))
                out.append(S.assemble(self.labels[labs[k]], S.decode_spans(x, [self.tags[j] for j in tg[k][:n]])))
        return out

    def n_params(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def info(self) -> dict[str, Any]:
        return {"family": "span_bilstm", **self.cfg, "params": self.n_params(), "best_epoch": self.best_epoch, "val_curve": self.curve,
                "train_rows_aligned": self.n_rows, "fit_s": round(self.fit_s, 1)}


def latency_ms(student: Any, texts: list[str], n: int = 200) -> float:
    """Median CPU wall time per request, one request at a time."""
    ts = []
    for x in texts[:n]:
        t0 = time.perf_counter()
        student.predict([x])
        ts.append(1000 * (time.perf_counter() - t0))
    ts.sort()
    return round(ts[len(ts) // 2], 3)
