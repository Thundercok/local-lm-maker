"""Linear student: bag of word/char n-grams -> softmax over the finite set of decisions (sparse, CPU).

Same features as linear_baseline.py (stage-1 bar), but reusable: fit / predict / proba / save.
It is a classifier: every output is one of the training decisions, so it is always valid JSON by
construction. Report it as a classifier, not as free generation.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch


def feats(t: str) -> set[str]:
    t = t.lower()
    w = re.findall(r"[\w/.-]+", t)
    f = ["w:" + x for x in w] + ["b:" + a + " " + b for a, b in zip(w, w[1:])]
    p = f" {t} "
    for n in (2, 3, 4, 5):
        f += [p[i : i + n] for i in range(len(p) - n + 1)]
    return set(f)


class LinearStudent:
    def __init__(self) -> None:
        self.V: dict[str, int] = {}
        self.labels: list[str] = []
        self.W: torch.Tensor | None = None
        self.b: torch.Tensor | None = None
        self.wd: float | None = None

    def _X(self, texts: list[str]) -> torch.Tensor:
        rows, cols, vals = [], [], []
        for i, t in enumerate(texts):
            ix = [self.V[f] for f in feats(t) if f in self.V]
            for j in ix:
                rows.append(i)
                cols.append(j)
                vals.append(1 / len(ix) ** 0.5)
        return torch.sparse_coo_tensor([rows, cols], vals, (len(texts), len(self.V))).coalesce()

    def _logits(self, X: torch.Tensor) -> torch.Tensor:
        return torch.sparse.mm(X, self.W) + self.b

    def fit(self, train: list[dict], val: list[dict], wds: tuple[float, ...] = (1e-5, 1e-4, 1e-3)) -> "LinearStudent":
        self.labels = sorted({r["target"] for r in train})
        L = {l: i for i, l in enumerate(self.labels)}
        self.V = {}
        for r in train:
            for f in feats(r["input"]):
                self.V.setdefault(f, len(self.V))
        xt, yt = self._X([r["input"] for r in train]), torch.tensor([L[r["target"]] for r in train])
        xv = self._X([r["input"] for r in val])
        best = None
        for wd in wds:
            W = torch.zeros(len(self.V), len(self.labels), requires_grad=True)
            b = torch.zeros(len(self.labels), requires_grad=True)
            o = torch.optim.LBFGS([W, b], max_iter=200, line_search_fn="strong_wolfe")

            def closure() -> torch.Tensor:
                o.zero_grad()
                loss = torch.nn.functional.cross_entropy(torch.sparse.mm(xt, W) + b, yt) + wd * (W**2).sum()
                loss.backward()
                return loss

            o.step(closure)
            with torch.no_grad():
                pv = (torch.sparse.mm(xv, W) + b).argmax(1).tolist()
            acc = sum(self.labels[p] == r["target"] for p, r in zip(pv, val)) / max(len(val), 1)
            if best is None or acc > best[0]:
                best = (acc, wd, W.detach(), b.detach())
        self.val_acc, self.wd, self.W, self.b = best
        return self

    @torch.no_grad()
    def proba(self, texts: list[str]) -> torch.Tensor:
        return torch.softmax(self._logits(self._X(texts)), dim=1)

    def predict(self, texts: list[str]) -> list[str]:
        return [self.labels[i] for i in self.proba(texts).argmax(1).tolist()]

    def n_params(self) -> int:
        return self.W.numel() + self.b.numel()

    def save(self, path: Path) -> None:
        torch.save({"V": self.V, "labels": self.labels, "W": self.W, "b": self.b, "wd": self.wd}, path)

    @classmethod
    def load(cls, path: Path) -> "LinearStudent":
        d = torch.load(path)
        s = cls()
        s.V, s.labels, s.W, s.b, s.wd = d["V"], d["labels"], d["W"], d["b"], d["wd"]
        return s


def load_rows(p: Path) -> list[dict]:
    return [json.loads(l) for l in Path(p).open() if l.strip()]
