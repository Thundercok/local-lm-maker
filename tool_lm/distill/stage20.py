"""Stage 20: 3-seed ensembles of the stage 19 span students (no new teacher calls, no new training).

  python -m tool_lm.distill.stage20 choose   # val_hard only: probability averaging vs majority vote; writes choose.json
  python -m tool_lm.distill.stage20 test     # chosen method, frozen test scored once per arm (sha checked); report.json
  python -m tool_lm.distill.stage20 report   # print the report (and McNemar) again from report.json

Probability averaging: mean of the tool-head softmax and of the per-token BIO softmax over the 3 seeds, then the usual
argmax + span copy + assemble. Majority vote: most common decoded JSON over the 3 seeds; no majority -> the seed with the
best val_hard exact. Synthetic data only.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from statistics import mean, median
from typing import Any

import torch

from tool_lm.distill import stage16 as S16
from tool_lm.distill import stage18 as S18
from tool_lm.distill import stage19 as S19
from tool_lm.distill import t2_spec as S
from tool_lm.distill import t2_span as P

OUT = Path("runs/distill_s20_ensemble")
METHODS = ("avg_prob", "vote")


def load(path: Path) -> P.SpanBiLSTM:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    st = P.SpanBiLSTM(**cfg)
    st.wv, st.cv = ck["wv"], {ch: i + 2 for i, ch in enumerate(P.CHARS)}
    st.labels = list(S.LABELS)
    st.tags = ["O"] + [f"{p}-{s}" for s in S.SLOTS for p in "BI"]
    st.net = P.Net(len(st.wv), len(st.labels), len(st.tags), cfg["wdim"], cfg["cdim"], cfg["chid"], cfg["hid"], cfg["layers"], cfg["drop"])
    st.net.load_state_dict(ck["state"])
    st.net.eval()
    st.best_epoch = ck["best_epoch"]
    return st


@torch.no_grad()
def probs(st: P.SpanBiLSTM, texts: list[str], batch: int = 256) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Per text: (tool-label probabilities, per-token tag probabilities [n_tokens, n_tags])."""
    st.net.eval()
    out = []
    for b in range(0, len(texts), batch):
        ch = texts[b : b + batch]
        seqs = [[t[0] for t in S.tokens(x)] or ["?"] for x in ch]
        w, c, mask = st._tensors(seqs)
        lc, lt = st.net(w, c, mask)
        pc, pt = lc.softmax(-1), lt.softmax(-1)
        for k, x in enumerate(ch):
            out.append((pc[k], pt[k, : len(S.tokens(x))]))
    return out


def avg_decode(text: str, parts: list[tuple[torch.Tensor, torch.Tensor]], labels: list[str], tags: list[str]) -> str:
    pc = torch.stack([p[0] for p in parts]).mean(0)
    pt = torch.stack([p[1] for p in parts]).mean(0)
    tg = [tags[j] for j in pt.argmax(-1).tolist()]
    return S.assemble(labels[int(pc.argmax())], S.decode_spans(text, tg))


def vote(outputs: list[str], order: list[int]) -> str:
    """Most common output (compared as parsed JSON); no majority -> outputs[order[0]] (best val_hard seed)."""
    keys = [json.dumps(json.loads(o), sort_keys=True) if S.validate(o).valid_json else o for o in outputs]
    (k, c), = Counter(keys).most_common(1)
    return outputs[keys.index(k)] if c > 1 else outputs[order[0]]


class Ensemble:
    def __init__(self, models: list[P.SpanBiLSTM], vh_exact: list[float]) -> None:
        self.models = models
        self.order = sorted(range(len(models)), key=lambda i: -vh_exact[i])

    def predict(self, texts: list[str], method: str) -> list[str]:
        if method == "avg_prob":
            ps = [probs(m, texts) for m in self.models]
            m0 = self.models[0]
            return [avg_decode(x, [p[i] for p in ps], m0.labels, m0.tags) for i, x in enumerate(texts)]
        outs = [m.predict(texts) for m in self.models]
        return [vote([o[i] for o in outs], self.order) for i in range(len(texts))]


def arm_ensemble(n: int) -> tuple[Ensemble, list[dict]]:
    res = [json.loads((S19.OUT / "arms" / f"n{n}_s{s}" / "result.json").read_text()) for s in S19.SEEDS]
    models = [load(S19.OUT / "arms" / f"n{n}_s{s}" / "best.pt") for s in S19.SEEDS]
    return Ensemble(models, [r["val_hard"]["exact"] for r in res]), res


def _arms() -> list[int]:
    return json.loads((S19.OUT / "manifest.json").read_text())["arms"]


def cmd_choose() -> None:
    S18.check()
    vh = S16.rows(S18.VH)
    golds, texts = [r["target"] for r in vh], [r["input"] for r in vh]
    out: dict[str, Any] = {"val_hard_sha256": S16.sha(S18.VH), "arms": {}}
    for n in _arms():
        ens, res = arm_ensemble(n)
        # check: reloaded checkpoints reproduce stage 19 val_hard exact
        single = [S16.score(golds, m.predict(texts))[0]["exact"] for m in ens.models]
        assert single == [r["val_hard"]["exact"] for r in res], (n, single)
        out["arms"][str(n)] = {"single": single, **{meth: S16.score(golds, ens.predict(texts, meth))[0]["exact"] for meth in METHODS}}
        print(n, out["arms"][str(n)], flush=True)
    out["mean"] = {meth: round(mean(a[meth] for a in out["arms"].values()), 2) for meth in METHODS}
    out["chosen"] = max(METHODS, key=lambda m: (out["mean"][m], m == "avg_prob"))
    out["rule"] = "highest mean val_hard exact over the 6 arms; tie -> avg_prob"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "choose.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["mean"]), out["chosen"])


def latency(fn: Any, texts: list[str]) -> float:
    ts = []
    for x in texts:
        t0 = time.perf_counter()
        fn([x])
        ts.append(1000 * (time.perf_counter() - t0))
    return round(median(ts), 2)


def cmd_test() -> None:
    if (OUT / "report.json").exists():
        raise SystemExit("test already scored; refusing to score again")
    ch = json.loads((OUT / "choose.json").read_text())
    meth = ch["chosen"]
    S18.check()
    test = S16.rows(S16.TEST)
    golds, texts = [r["target"] for r in test], [r["input"] for r in test]
    teacher = json.loads((S16.OUT / "teacher_test.json").read_text())["test"]["exact"]
    rep: dict[str, Any] = {"method": meth, "chosen_on": "val_hard", "val_hard_choice": ch["mean"], "test_sha256": S16.sha(S16.TEST),
                           "val_hard_sha256": S16.sha(S18.VH), "git": S16.git_hash(), "seeds": S19.SEEDS, "teacher_exact": teacher,
                           "made_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "arms": {}}
    s19 = json.loads((S19.OUT / "report.json").read_text())["arms"]
    for n in _arms():
        ens, res = arm_ensemble(n)
        S18.check()
        preds = ens.predict(texts, meth)
        m, ex = S16.score(golds, preds)
        d = OUT / "arms" / f"n{n}"
        S16.write(d / "test_preds.jsonl", [{"input": r["input"], "gold": r["target"], "pred": p, "kind": r["kind"], "ok": e}
                                           for r, p, e in zip(test, preds, ex)])
        singles = [r["test"]["exact"] for r in res]
        ok_s = [[x["ok"] for x in S16.rows(S19.OUT / "arms" / f"n{n}_s{s}" / "test_preds.jsonl")] for s in S19.SEEDS]
        lat_txt = texts[:200]
        rep["arms"][str(n)] = {
            "n": n, "ensemble": m, "single_exact": singles, "single_mean": round(mean(singles), 2), "single_best": max(singles),
            "single_best_on_val_hard": singles[ens.order[0]], "pct_of_teacher": round(100 * m["exact"] / teacher, 1),
            "vs_single": [S16.mcnemar(o, ex) for o in ok_s],
            "latency_ms": {"single": latency(ens.models[0].predict, lat_txt), "ensemble": latency(lambda t: ens.predict(t, meth), lat_txt)},
            "cost_min": {"teacher_gpu": s19[str(n)]["cost_min"]["teacher_gpu"],
                         "student_cpu_3_seeds": round(3 * s19[str(n)]["cost_min"]["student_cpu_per_seed"], 1)},
        }
        print(n, m["exact"], singles, flush=True)
    (OUT / "report.json").write_text(json.dumps(rep, indent=2))
    cmd_report()


def cmd_report() -> None:
    rep = json.loads((OUT / "report.json").read_text())
    for n, a in rep["arms"].items():
        print(n, a["ensemble"]["exact"], a["single_mean"], a["single_best"], a["pct_of_teacher"],
              [(x["fixed"], x["broken"], x["p"]) for x in a["vs_single"]], a["latency_ms"], a["cost_min"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["choose", "test", "report"])
    a = ap.parse_args()
    {"choose": cmd_choose, "test": cmd_test, "report": cmd_report}[a.cmd]()


if __name__ == "__main__":
    main()
