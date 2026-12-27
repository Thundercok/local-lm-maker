"""Stage 18: a template-disjoint selection set (val_hard) for the span student; 4 arms x 3 seeds.

  python -m tool_lm.distill.stage18 freeze   # build val_hard (new verbs/templates/values), freeze sha256
  python -m tool_lm.distill.stage18 run      # 4 arms x 3 seeds; early stopping on val_hard; frozen test scored once each
  python -m tool_lm.distill.stage18 report   # mean/spread, per-seed + pooled McNemar, val_hard-test correlation

Rules fixed before training: SpanBiLSTM config from stage 17 (hid 256, word drop 0.25), max 40 epochs, patience 6,
checkpoint = best val_hard exact (ties: earliest epoch). Seeds 42, 1, 2. Synthetic data only.
"""

from __future__ import annotations

import argparse
import json
import time
from math import comb
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from tool_lm.distill import stage16 as S16
from tool_lm.distill import t2_spec as S
from tool_lm.distill import t2_span as P

OUT = Path("runs/distill_s18_valhard")
VH = OUT / "val_hard.frozen.jsonl"
SEEDS = (42, 1, 2)
ARMS = ("a0_base", "a1_teacher", "a2_boundary", "a3_rewrites")
CFG = dict(hid=256, word_drop=0.25, epochs=40, patience=6)


def cmd_freeze() -> None:
    if VH.exists():
        raise SystemExit(f"{VH} is frozen; refusing to overwrite")
    d = S.generate()
    excl = {r["input"].lower() for s in d.values() for r in s} | {r["input"].lower() for r in S.boundary_items()}
    for f in ("para", "new_kept", "rewrites"):
        excl |= {r["input"].lower() for r in S16.rows(S16.OUT / "teacher" / f"{f}.jsonl")}
    vh = S.generate_val_hard(exclude=excl)
    S16.write(VH, vh)
    fw = lambda rs: {S.first_word(r["input"]) for r in rs}
    man = {"n": len(vh), "seed": 18, "sha256": S16.sha(VH), "git": S16.git_hash(), "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "first_words_shared_with_test": sorted(fw(vh) & fw(d["test"])), "first_words_shared_with_train": sorted(fw(vh) & fw(d["train"])),
           "test_sha256": S16.sha(S16.TEST), "rules": {"config": CFG, "seeds": SEEDS, "checkpoint": "best val_hard exact, earliest on ties"}}
    (OUT / "val_hard_manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps(man, indent=2))


def check() -> None:
    S16.check_frozen()
    assert S16.sha(VH) == json.loads((OUT / "val_hard_manifest.json").read_text())["sha256"], "val_hard changed"


def cmd_run() -> None:
    check()
    vh, val, test = S16.rows(VH), S16.rows(S16.DATA / "val.jsonl"), S16.rows(S16.TEST)
    golds = [r["target"] for r in test]
    data = S16.arm_data()
    for arm in ARMS:
        for seed in SEEDS:
            d = OUT / "arms" / f"{arm}_s{seed}"
            if (d / "result.json").exists():
                continue
            t0 = time.time()
            st = P.SpanBiLSTM(seed=seed, **CFG).fit(data[arm], vh, d)
            preds = st.predict([r["input"] for r in test])
            m, ex = S16.score(golds, preds)
            mvh, _ = S16.score([r["target"] for r in vh], st.predict([r["input"] for r in vh]))
            mv, _ = S16.score([r["target"] for r in val], st.predict([r["input"] for r in val]))
            S16.write(d / "test_preds.jsonl", [{"input": r["input"], "gold": r["target"], "pred": p, "kind": r["kind"], "ok": e}
                                               for r, p, e in zip(test, preds, ex)])
            res = {"arm": arm, "seed": seed, "train_rows": len(data[arm]), "test": m, "val_hard": mvh, "val": mv,
                   "info": st.info(), "wall_s": round(time.time() - t0, 1)}
            (d / "result.json").write_text(json.dumps(res, indent=2))
            print(arm, seed, m["exact"], mvh["exact"], mv["exact"], st.best_epoch, flush=True)


def _binom_p(fixed: int, broken: int) -> float:
    m = fixed + broken
    return 1.0 if m == 0 else min(1.0, 2 * sum(comb(m, i) for i in range(min(fixed, broken) + 1)) / 2**m)


def _corr(x: list[float], y: list[float]) -> float:
    mx, my = mean(x), mean(y)
    sx, sy = sum((a - mx) ** 2 for a in x) ** 0.5, sum((b - my) ** 2 for b in y) ** 0.5
    return round(sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy), 3) if sx and sy else float("nan")


def _rank(x: list[float]) -> list[float]:
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def cmd_report() -> None:
    check()
    R = {(a, s): json.loads((OUT / "arms" / f"{a}_s{s}" / "result.json").read_text()) for a in ARMS for s in SEEDS}
    OK = {(a, s): [x["ok"] for x in S16.rows(OUT / "arms" / f"{a}_s{s}" / "test_preds.jsonl")] for a in ARMS for s in SEEDS}
    s16 = {a: [x["ok"] for x in S16.rows(S16.OUT / "arms" / a / "test_preds.jsonl")] for a in ARMS}
    s17 = {a: [x["ok"] for x in S16.rows(Path("runs/distill_s17_span/arms") / a / "test_preds.jsonl")] for a in ARMS}
    out: dict[str, Any] = {"test_sha256": S16.sha(S16.TEST), "val_hard_sha256": S16.sha(VH), "config": CFG, "seeds": SEEDS, "arms": {}}
    keys = ("exact", "tool_acc", "arg_exact", "per_slot", "valid_json", "valid_schema")
    for i, a in enumerate(ARMS):
        rec: dict[str, Any] = {"train_rows": R[(a, SEEDS[0])]["train_rows"]}
        for k in keys:
            v = [R[(a, s)]["test"][k] for s in SEEDS]
            rec[k] = {"mean": round(mean(v), 2), "sd": round(stdev(v), 2) if len(v) > 1 else None, "min": min(v), "max": max(v), "per_seed": v}
        rec["val_hard_exact"] = [R[(a, s)]["val_hard"]["exact"] for s in SEEDS]
        rec["val_exact"] = [R[(a, s)]["val"]["exact"] for s in SEEDS]
        rec["best_epoch"] = [R[(a, s)]["info"]["best_epoch"] for s in SEEDS]
        if i:
            per = [S16.mcnemar(OK[(ARMS[i - 1], s)], OK[(a, s)]) for s in SEEDS]
            f, b = sum(x["fixed"] for x in per), sum(x["broken"] for x in per)
            rec["vs_prev"] = {"per_seed": per, "pooled": {"fixed": f, "broken": b, "p": float(f"{_binom_p(f, b):.2g}")}}
        per = [S16.mcnemar(s16[a], OK[(a, s)]) for s in SEEDS]
        rec["vs_s16_linear"] = per
        rec["vs_s17_seed42"] = S16.mcnemar(s17[a], OK[(a, 42)])
        out["arms"][a] = rec
    per = [S16.mcnemar(OK[("a0_base", s)], OK[("a3_rewrites", s)]) for s in SEEDS]
    f, b = sum(x["fixed"] for x in per), sum(x["broken"] for x in per)
    out["a3_vs_a0"] = {"per_seed": per, "pooled": {"fixed": f, "broken": b, "p": float(f"{_binom_p(f, b):.2g}")}}
    t = [R[k]["test"]["exact"] for k in R]
    vh = [R[k]["val_hard"]["exact"] for k in R]
    v = [R[k]["val"]["exact"] for k in R]
    tm = [mean(R[(a, s)]["test"]["exact"] for s in SEEDS) for a in ARMS]
    vhm = [mean(R[(a, s)]["val_hard"]["exact"] for s in SEEDS) for a in ARMS]
    vm = [mean(R[(a, s)]["val"]["exact"] for s in SEEDS) for a in ARMS]
    out["correlation"] = {
        "n_points": len(t),
        "val_hard_vs_test_pearson": _corr(vh, t), "val_hard_vs_test_spearman": _corr(_rank(vh), _rank(t)),
        "val_vs_test_pearson": _corr(v, t), "val_vs_test_spearman": _corr(_rank(v), _rank(t)),
        "arm_means_val_hard_vs_test_pearson": _corr(vhm, tm), "arm_means_val_vs_test_pearson": _corr(vm, tm),
        "arm_rank_test": sorted(ARMS, key=lambda a: -tm[ARMS.index(a)]), "arm_rank_val_hard": sorted(ARMS, key=lambda a: -vhm[ARMS.index(a)]),
    }
    out["note_latency"] = "same architecture as stage 17: 2.4-2.9 ms/request on CPU"
    (OUT / "report.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["freeze", "run", "report"])
    a = ap.parse_args()
    {"freeze": cmd_freeze, "run": cmd_run, "report": cmd_report}[a.cmd]()


if __name__ == "__main__":
    main()
