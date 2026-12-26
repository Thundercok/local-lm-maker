"""Stage 16 students, both trained from scratch (linear on CPU; Transformer on MPS once the teacher is done).

LinearToolSlot: linear n-gram tool classifier (13 labels) + linear per-token BIO slot tagger; outputs are assembled
                into JSON with no repair (a missing required slot stays missing, so the output can be schema-invalid).
TinyGen:        the tool_lm char-level decoder-only Transformer (RMSNorm/RoPE/SwiGLU) generating the JSON; raw greedy.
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
import torch.nn.functional as F

from tool_lm.distill import t2_spec as S
from tool_lm.distill.linear import LinearStudent


# ---------------------------------------------------------------- linear: classifier + tagger
def _shape(w: str) -> str:
    s = re.sub(r"[A-Z]", "A", w)
    s = re.sub(r"[a-z]", "a", s)
    s = re.sub(r"\d", "d", s)
    return re.sub(r"(.)\1+", r"\1\1", s)


def tok_feats(toks: list[str], i: int) -> list[str]:
    w = toks[i]
    lw = w.lower()
    g = lambda j: toks[j].lower() if 0 <= j < len(toks) else ("<s>" if j < 0 else "</s>")
    f = ["w:" + lw, "sh:" + _shape(w), "p1:" + lw[:1], "p2:" + lw[:2], "p3:" + lw[:3], "s2:" + lw[-2:], "s3:" + lw[-3:],
         "w-1:" + g(i - 1), "w+1:" + g(i + 1), "w-2:" + g(i - 2), "w+2:" + g(i + 2),
         "b-1:" + g(i - 1) + "|" + lw, "b+1:" + lw + "|" + g(i + 1), "c:" + g(i - 1) + "|" + g(i + 1),
         "pos:" + str(min(i, 6)), "rpos:" + str(min(len(toks) - 1 - i, 6)), "bias"]
    if "." in w and not w.endswith("."):
        f.append("ext:" + lw.rsplit(".", 1)[1])
    if w[:1].isupper():
        f.append("cap")
    if re.fullmatch(r"\d+(\.\d+)?", w):
        f.append("num")
    for j in range(max(0, i - 4), i):  # bag of the previous 4 words
        f.append("prev:" + toks[j].lower())
    return f


class LinearTagger:
    def __init__(self) -> None:
        self.V: dict[str, int] = {}
        self.tags: list[str] = []

    def _X(self, seqs: list[list[str]], grow: bool = False, prev: list[list[str]] | None = None,
           only: int | None = None) -> torch.Tensor:
        """prev: previous-token tags per sequence (MEMM features); only: build rows for token position `only`."""
        r, c, v, n = [], [], [], 0
        for si, toks in enumerate(seqs):
            for i in (range(len(toks)) if only is None else ([only] if only < len(toks) else [])):
                fs = tok_feats(toks, i)
                if prev is not None:
                    pt = prev[si][i - 1] if i > 0 else "<s>"
                    fs = fs + ["pt:" + pt, "pt|w:" + pt + "|" + toks[i].lower(), "pt|sh:" + pt + "|" + _shape(toks[i])]
                ix = []
                for f in fs:
                    if f not in self.V and grow:
                        self.V[f] = len(self.V)
                    if f in self.V:
                        ix.append(self.V[f])
                for j in ix:
                    r.append(n)
                    c.append(j)
                    v.append(1 / math.sqrt(len(ix)))
                n += 1
        return torch.sparse_coo_tensor([r, c], v, (n, len(self.V))).coalesce()

    def fit(self, seqs: list[list[str]], tagss: list[list[str]], wd: float) -> "LinearTagger":
        self.tags = sorted({t for ts in tagss for t in ts})
        T = {t: i for i, t in enumerate(self.tags)}
        X = self._X(seqs, grow=True, prev=tagss)
        y = torch.tensor([T[t] for ts in tagss for t in ts])
        W = torch.zeros(len(self.V), len(self.tags), requires_grad=True)
        b = torch.zeros(len(self.tags), requires_grad=True)
        o = torch.optim.LBFGS([W, b], max_iter=200, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            o.zero_grad()
            loss = F.cross_entropy(torch.sparse.mm(X, W) + b, y) + wd * (W**2).sum()
            loss.backward()
            return loss

        o.step(closure)
        self.W, self.b = W.detach(), b.detach()
        return self

    @torch.no_grad()
    def predict(self, seqs: list[list[str]]) -> list[list[str]]:
        """Greedy left to right (MEMM): position i sees the predicted tag of position i-1."""
        out: list[list[str]] = [[""] * len(t) for t in seqs]
        for i in range(max((len(t) for t in seqs), default=0)):
            live = [k for k, t in enumerate(seqs) if i < len(t)]
            X = self._X([seqs[k] for k in live], prev=[out[k] for k in live], only=i)
            p = (torch.sparse.mm(X, self.W) + self.b).argmax(1).tolist()
            for k, j in zip(live, p):
                out[k][i] = self.tags[j]
        return out


class LinearToolSlot:
    def fit(self, train: list[dict], val: list[dict], wds: tuple[float, ...] = (1e-5, 1e-4, 1e-3)) -> "LinearToolSlot":
        lab = lambda r: S.label_of(json.loads(r["target"]))
        self.clf = LinearStudent().fit([{"input": r["input"], "target": lab(r)} for r in train],
                                       [{"input": r["input"], "target": lab(r)} for r in val], wds)
        seqs, tagss = [], []
        for r in train:
            o = json.loads(r["target"])
            tags = S.align(r["input"], o["args"]) if o["tool"] != "abstain" else ["O"] * len(S.tokens(r["input"]))
            if tags is not None:
                seqs.append([t[0] for t in S.tokens(r["input"])])
                tagss.append(tags)
        self.n_tag_rows = len(seqs)
        best = None
        for wd in wds:  # tagger weight decay picked on val exact (with the chosen classifier)
            self.tagger = LinearTagger().fit(seqs, tagss, wd)
            acc = sum(json.loads(p) == json.loads(r["target"]) for p, r in zip(self.predict([r["input"] for r in val]), val)) / len(val)
            if best is None or acc > best[0]:
                best = (acc, wd, self.tagger)
        self.tag_val, self.tag_wd, self.tagger = best
        return self

    def predict(self, texts: list[str]) -> list[str]:
        labs = self.clf.predict(texts)
        tagss = self.tagger.predict([[t[0] for t in S.tokens(x)] for x in texts])
        return [S.assemble(l, S.decode_spans(x, tg)) for l, x, tg in zip(labs, texts, tagss)]

    def n_params(self) -> int:
        return self.clf.n_params() + self.tagger.W.numel() + self.tagger.b.numel()

    def info(self) -> dict[str, Any]:
        return {"family": "linear", "clf_wd": self.clf.wd, "tag_wd": self.tag_wd, "tag_rows": self.n_tag_rows, "params": self.n_params()}


# ---------------------------------------------------------------- tiny Transformer (char level, JSON generation)
class TinyGen:
    def __init__(self, preset: str = "tiny", seed: int = 42, epochs: int = 40, lr: float = 1e-3, batch: int = 32,
                 max_len: int = 256, patience: int = 8, device: str = "mps") -> None:
        self.preset, self.seed, self.epochs, self.lr, self.batch, self.max_len, self.patience = preset, seed, epochs, lr, batch, max_len, patience
        self.device = torch.device(device if device != "mps" or torch.backends.mps.is_available() else "cpu")

    def _enc(self, x: str, y: str | None = None) -> tuple[list[int], int]:
        x = x[: self.max_len - 130]
        if y is None:
            ids = self.tok.encode_prompt(x)
            return ids, len(ids)
        return self.tok.encode_example(x, y)

    def fit(self, train: list[dict], val: list[dict], out: Path | None = None) -> "TinyGen":
        from tool_lm.model.tokenizer import CharTokenizer
        from tool_lm.model.transformer import ModelConfig, ToolTransformer

        torch.manual_seed(self.seed)
        rng = random.Random(self.seed)
        self.tok = CharTokenizer()
        self.model = ToolTransformer(ModelConfig.from_preset(self.preset, vocab_size=self.tok.vocab_size, max_seq_len=self.max_len)).to(self.device)
        data = [self._enc(r["input"], r["target"]) for r in train]
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.1, betas=(0.9, 0.95))
        steps_per = math.ceil(len(data) / self.batch)
        total, warm = steps_per * self.epochs, steps_per
        best, bad, step, self.curve = (-1.0, None, 0), 0, 0, []
        t0 = time.time()
        for ep in range(self.epochs):
            self.model.train()
            order = list(range(len(data)))
            rng.shuffle(order)
            order.sort(key=lambda i: len(data[i][0]) // 16 + rng.random())  # rough length buckets
            batches = [order[i : i + self.batch] for i in range(0, len(order), self.batch)]
            rng.shuffle(batches)
            for bi in batches:
                lr = self.lr * min(1, (step + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, step / total))))
                for g in opt.param_groups:
                    g["lr"] = lr
                L = -(-max(len(data[i][0]) for i in bi) // 32) * 32  # few distinct shapes on MPS
                x = torch.full((len(bi), L), self.tok.pad_id)
                y = torch.full((len(bi), L), -100)
                for k, i in enumerate(bi):
                    ids, pl = data[i]
                    x[k, : len(ids)] = torch.tensor(ids)
                    y[k, pl - 1 : len(ids) - 1] = torch.tensor(ids[pl:])
                x, y = x.to(self.device), y.to(self.device)
                loss = F.cross_entropy(self.model(x).reshape(-1, self.tok.vocab_size), y.reshape(-1), ignore_index=-100)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                step += 1
            acc = self.tf_exact(val)
            self.curve.append(round(100 * acc, 2))
            print(f"  [{self.preset}] epoch {ep + 1} loss {loss.item():.3f} val tf-exact {100 * acc:.2f} ({time.time() - t0:.0f}s)", flush=True)
            if acc > best[0]:
                best, bad = (acc, {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}, ep + 1), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.val_exact, self.best_epoch = best[0], best[2]
        self.model.load_state_dict(best[1])
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            torch.save({"state": best[1], "preset": self.preset, "seed": self.seed, "best_epoch": self.best_epoch}, out / "best.pt")
        return self

    @torch.no_grad()
    def tf_exact(self, val: list[dict]) -> float:
        """Share of val rows where every teacher-forced argmax equals the gold next token (target + eos).
        This equals greedy exact match on the canonical string: greedy follows gold iff every step's argmax is gold."""
        self.model.eval()
        ok = 0
        for c0 in range(0, len(val), 128):
            ch = [self._enc(r["input"], r["target"]) for r in val[c0 : c0 + 128]]
            L = -(-max(len(i) for i, _ in ch) // 32) * 32
            x = torch.full((len(ch), L), self.tok.pad_id)
            for k, (ids, _) in enumerate(ch):
                x[k, : len(ids)] = torch.tensor(ids)
            pred = self.model(x.to(self.device)).argmax(-1).cpu()
            for k, (ids, pl) in enumerate(ch):
                ok += bool((pred[k, pl - 1 : len(ids) - 1] == torch.tensor(ids[pl:])).all())
        return ok / len(val)

    @torch.no_grad()
    def predict(self, texts: list[str], max_new: int = 110, chunk: int = 256) -> list[str]:
        """Raw greedy decoding, no constraint. Rows are right-padded: with causal attention, the logit at a row's
        last real position depends only on that row's real tokens, so pads after it change nothing."""
        self.model.eval()
        out: list[str] = []
        for c0 in range(0, len(texts), chunk):
            enc = [self._enc(t)[0] for t in texts[c0 : c0 + chunk]]
            B, Lmax = len(enc), max(map(len, enc))
            T = min(self.max_len, Lmax + max_new)
            x = torch.full((B, T), self.tok.pad_id, dtype=torch.long)
            for k, e in enumerate(enc):
                x[k, : len(e)] = torch.tensor(e)
            x = x.to(self.device)
            pos = torch.tensor([len(e) for e in enc], device=self.device)
            done = torch.zeros(B, dtype=torch.bool, device=self.device)
            rows_ = torch.arange(B, device=self.device)
            while not bool(done.all()) and int(pos[~done].max()) < T:
                logits = self.model(x)  # fixed shape: no MPS recompiles
                nxt = logits[rows_, pos - 1].argmax(-1)
                live = ~done & (pos < T)
                nxt = torch.where(live, nxt, torch.full_like(nxt, self.tok.pad_id))
                x[rows_[live], pos[live]] = nxt[live]
                done |= live & (nxt == self.tok.eos_id)
                pos = torch.where(live & ~done, pos + 1, pos)
                done |= pos >= T
            xc = x.cpu().tolist()
            for k, e in enumerate(enc):
                ids = []
                for t in xc[k][len(e):]:
                    if t in (self.tok.eos_id, self.tok.pad_id):
                        break
                    ids.append(t)
                out.append(self.tok.decode(ids, skip_special=True))
        return out

    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def info(self) -> dict[str, Any]:
        return {"family": "transformer", "preset": self.preset, "params": self.n_params(), "best_epoch": self.best_epoch,
                "val_curve": self.curve, "epochs_max": self.epochs, "lr": self.lr, "device": str(self.device)}
