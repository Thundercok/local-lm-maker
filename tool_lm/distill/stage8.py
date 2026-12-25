"""Stage 8: clean held-out re-test of stage 7, and student-chosen (uncertainty) labels vs random labels.

Base train = orig + paraphrases + pools (spec-v2 labels), as stage 5/7.
Arms (all = base + extra labelled items):
  a0            nothing extra
  hand90        the stage-7 hand-written boundary set (90)
  unc{k}        top-k items of the unlabeled pool by smallest top-2 margin under the a0 student (one round)
  rnd{k}_d{d}   random k from the unlabeled pool; draw d is one permutation, k takes its prefix (nested, paired)
  k in 30/60/90, d in 0/1/2. Labels of selected pool items are revealed from the rule label (simulated annotator).
Primary test: frozen held-out (runs/distill_s8_heldout/test_boundary_heldout.frozen.jsonl), sha256 checked, scored once
per arm. Old fresh test reported as secondary only. Weight decay picked on val, as before.
Selective prediction (fixed in advance): per arm, tau = 5th percentile of the student's max-prob on val; predictions
with max-prob < tau are sent to escalate. Report held-out coverage and accuracy on the covered items.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

import torch

from tool_lm.distill.boundary_set import build as build_boundary
from tool_lm.distill.linear import LinearStudent, load_rows
from tool_lm.distill.stage3 import D, S1, strip
from tool_lm.distill.stage7 import S5, mcnemar
from tool_lm.distill.unlabeled_pool import build as build_pool, check as check_pool

R = Path("runs/distill_s8_heldout")
HELD = R / "test_boundary_heldout.frozen.jsonl"
HELD_SHA = "0d0c4f73a8cb83e891686964988fe0e3c45e9a6e6cf1b6d49d4f0c7806608a89"
FRESH = S5 / "test_ood_fresh.frozen.jsonl"
FRESH_SHA_PREFIX = "cb8235833b3a36fb"
KS = (30, 60, 90)
DRAWS = (0, 1, 2)


def score(s: LinearStudent, held: list[dict], fresh: list[dict], strict: list[int], val: list[dict]) -> dict:
    out: dict = {"wd": s.wd, "val_acc": round(100 * s.val_acc, 2), "acc": {}, "correct": {}}
    P = s.proba([r["input"] for r in held])
    pred = [s.labels[i] for i in P.argmax(1).tolist()]
    c = [int(p == r["target"]) for p, r in zip(pred, held)]
    out["correct"]["heldout"] = c
    out["acc"]["heldout"] = round(100 * sum(c) / len(c), 2)
    for part in ("boundary", "regression"):
        ix = [i for i, r in enumerate(held) if r["part"] == part]
        out["correct"][f"heldout_{part}"] = [c[i] for i in ix]
        out["acc"][f"heldout_{part}"] = round(100 * sum(c[i] for i in ix) / len(ix), 2)
    grp = collections.defaultdict(lambda: [0, 0])
    for x, r in zip(c, held):
        grp[r["kind"]][0] += x
        grp[r["kind"]][1] += 1
    out["heldout_by_kind"] = {k: f"{a}/{n}" for k, (a, n) in grp.items()}
    out["heldout_errors"] = [{"input": r["input"], "gold": r["label"], "pred": p} for p, r, x in zip(pred, held, c) if not x]
    fc = [int(p == r["target"]) for p, r in zip(s.predict([r["input"] for r in fresh]), fresh)]
    out["acc"]["fresh_secondary"] = round(100 * sum(fc) / len(fc), 2)
    out["acc"]["fresh_strict_secondary"] = round(100 * sum(fc[i] for i in strict) / len(strict), 2)
    # selective prediction: tau from val only
    pv = s.proba([r["input"] for r in val]).max(1).values
    tau = float(torch.quantile(pv, 0.05))
    conf = P.max(1).values.tolist()
    cov = [i for i, q in enumerate(conf) if q >= tau]
    esc = [i for i in range(len(held)) if i not in set(cov)]
    out["selective"] = {"tau": round(tau, 4), "coverage": round(100 * len(cov) / len(held), 2),
                        "acc_covered": round(100 * sum(c[i] for i in cov) / max(len(cov), 1), 2),
                        "n_escalated": len(esc), "escalated_were_wrong": sum(1 - c[i] for i in esc),
                        "errors_left_in_covered": sum(1 - c[i] for i in cov)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    assert hashlib.sha256(HELD.read_bytes()).hexdigest() == HELD_SHA
    assert hashlib.sha256(FRESH.read_bytes()).hexdigest().startswith(FRESH_SHA_PREFIX)

    orig, val = strip(load_rows(D / "train.jsonl")), load_rows(D / "val.jsonl")
    para = strip(load_rows(S1 / "teacher/paraphrases.jsonl"))
    base = orig + para + strip(load_rows(S5 / "pools_v2.jsonl"))
    held, fresh = load_rows(HELD), load_rows(FRESH)
    strict = json.loads((S5 / "audit_fresh.json").read_text())["strict_subset_idx"]
    pool = build_pool()
    chk = check_pool(pool, held)
    assert not any(chk.values()), chk
    (R / "unlabeled_pool.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pool))
    hand = build_boundary()

    res: dict = {"heldout_sha256": HELD_SHA, "n_pool": len(pool), "n_base": len(base), "pool_check": chk, "arms": {}}

    def run(name: str, extra: list[dict], meta: dict) -> LinearStudent:
        s = LinearStudent().fit(base + strip(extra), val)
        out = {**meta, "n_extra": len(extra), **score(s, held, fresh, strict, val)}
        res["arms"][name] = out
        print(name, out["acc"], out["heldout_by_kind"], out["selective"], flush=True)
        return s

    s0 = run("a0", [], {})
    P = s0.proba([r["input"] for r in pool])
    top2 = P.topk(2, dim=1).values
    margin = (top2[:, 0] - top2[:, 1]).tolist()
    order = sorted(range(len(pool)), key=lambda i: margin[i])
    run("hand90", hand, {"source": "stage-7 hand-written boundary set"})
    for k in KS:
        pick = [pool[i] for i in order[:k]]
        run(f"unc{k}", pick, {"source": "uncertainty (smallest margin under a0)", "k": k,
                              "picked_labels": dict(collections.Counter(r["label"] for r in pick)),
                              "max_margin_picked": round(margin[order[k - 1]], 4)})
    for d in DRAWS:
        perm = random.Random(2000 + d).sample(range(len(pool)), len(pool))
        for k in KS:
            pick = [pool[i] for i in perm[:k]]
            run(f"rnd{k}_d{d}", pick, {"source": "random", "k": k, "draw": d,
                                      "picked_labels": dict(collections.Counter(r["label"] for r in pick))})
    pool_acc_a0 = [int(s0.labels[i] == r["target"]) for i, r in zip(P.argmax(1).tolist(), pool)]
    res["a0_pool_acc"] = round(100 * sum(pool_acc_a0) / len(pool), 2)
    ref = res["arms"]["a0"]["correct"]
    res["mcnemar_vs_a0"] = {n: {sp: mcnemar(ref[sp], a["correct"][sp]) for sp in ("heldout", "heldout_boundary", "heldout_regression")}
                            for n, a in res["arms"].items() if n != "a0"}
    (R / "stage8.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({n: v["heldout"] for n, v in res["mcnemar_vs_a0"].items()}))


if __name__ == "__main__":
    main()
