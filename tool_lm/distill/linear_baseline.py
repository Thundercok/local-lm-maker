"""Bar to beat: bag of word/char n-grams + linear softmax over the finite set of gold decisions.

Regularization is chosen on val only. Scored with tool_lm.metrics on test_id / test_ood (and the audit's
strict OOD subset if given). Runs on CPU in about a minute.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch

from tool_lm.metrics import compute_metrics


def feats(t: str) -> set[str]:
    t = t.lower()
    w = re.findall(r"[\w/.-]+", t)
    f = ["w:" + x for x in w] + ["b:" + a + " " + b for a, b in zip(w, w[1:])]
    p = f" {t} "
    for n in (2, 3, 4, 5):
        f += [p[i : i + n] for i in range(len(p) - n + 1)]
    return set(f)


def load(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default="tool_lm/data/splits_v2")
    ap.add_argument("--audit", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    d = Path(args.data_dir)
    tr, va = load(d / "train.jsonl"), load(d / "val.jsonl")
    labs = sorted({r["target"] for r in tr})
    L = {l: i for i, l in enumerate(labs)}
    V: dict[str, int] = {}
    for r in tr:
        for f in feats(r["input"]):
            V.setdefault(f, len(V))

    def X(rows: list[dict]) -> torch.Tensor:
        m = torch.zeros(len(rows), len(V))
        for i, r in enumerate(rows):
            ix = [V[f] for f in feats(r["input"]) if f in V]
            if ix:
                m[i, ix] = 1 / len(ix) ** 0.5
        return m

    xt, yt, xv = X(tr), torch.tensor([L[r["target"]] for r in tr]), X(va)
    best = None
    for wd in (1e-5, 1e-4, 1e-3):
        torch.manual_seed(0)
        W = torch.nn.Linear(len(V), len(labs))
        o = torch.optim.LBFGS(W.parameters(), max_iter=200, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            o.zero_grad()
            loss = torch.nn.functional.cross_entropy(W(xt), yt) + wd * (W.weight**2).sum()
            loss.backward()
            return loss

        o.step(closure)
        with torch.no_grad():
            acc = sum(labs[p] == r["target"] for p, r in zip(W(xv).argmax(1).tolist(), va)) / len(va)
        if best is None or acc > best[0]:
            best = (acc, wd, W)
    _, wd, W = best
    res = {"data_dir": str(d), "n_train": len(tr), "n_features": len(V), "n_classes": len(labs), "chosen_wd": wd, "val_acc": round(best[0] * 100, 2), "splits": {}}
    for split in ("test_id", "test_ood"):
        rows, recs = load(d / f"{split}.jsonl"), []
        with torch.no_grad():
            for r in rows:
                t = time.perf_counter()
                p = labs[W(X([r])).argmax().item()]
                recs.append({"input": r["input"], "gold": r["target"], "pred": p, "latency_ms": (time.perf_counter() - t) * 1e3})
        res["splits"][split], _ = compute_metrics(recs)
        if split == "test_ood" and args.audit:
            idx = json.loads(Path(args.audit).read_text())["strict_subset_idx"]
            if idx:
                res["splits"]["test_ood_strict"], _ = compute_metrics([recs[i] for i in idx])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print({s: (m["n"], m["exact_match_pct"]) for s, m in res["splits"].items()}, "wd", wd)


if __name__ == "__main__":
    main()
