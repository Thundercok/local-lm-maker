"""Stage 10b: do teacher rewrites of the 90 hand-labelled items (human label kept) add over the 90 alone?

Fixed in advance:
  arms      a0 = base; hand90 = base + boundary set; hand90_para = base + boundary set + its guarded teacher rewrites
  primary   exact two-sided McNemar, hand90_para vs hand90, on all 200 held-out-v2 items, alpha 0.05
  secondary vs a0; boundary / regression parts; per kind; held-out v1; held-out-v2 "strict" subset = boundary items
            whose leading verb is never a leading verb of a kept rewrite (the teacher did not happen to supply it)
Base = orig + paraphrases + pools (spec-v2 labels); wd picked on val. Each test scored once per arm.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

import torch

from tool_lm.distill.boundary_set import build as build_boundary
from tool_lm.distill.heldout2 import first_word
from tool_lm.distill.linear import LinearStudent, load_rows
from tool_lm.distill.stage3 import D, S1, strip
from tool_lm.distill.stage7 import S5, mcnemar
from tool_lm.distill.stage9 import HELD1, HELD1_SHA, HELD2, HELD2_SHA

R = Path("runs/distill_s10_amplify")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    assert hashlib.sha256(HELD2.read_bytes()).hexdigest() == HELD2_SHA
    assert hashlib.sha256(HELD1.read_bytes()).hexdigest() == HELD1_SHA
    orig, val = strip(load_rows(D / "train.jsonl")), load_rows(D / "val.jsonl")
    base = orig + strip(load_rows(S1 / "teacher/paraphrases.jsonl")) + strip(load_rows(S5 / "pools_v2.jsonl"))
    h2, h1 = load_rows(HELD2), load_rows(HELD1)
    hand, para = build_boundary(), load_rows(R / "hand_para.jsonl")
    para_verbs = {first_word(r["input"]) for r in para}
    strict = [i for i, r in enumerate(h2) if r["part"] == "boundary" and first_word(r["input"]) not in para_verbs]
    h2_verbs = {first_word(r["input"]) for r in h2 if r["part"] == "boundary"}
    res: dict = {"n_para": len(para), "para_by_kind": dict(collections.Counter(r["kind"] for r in para)),
                 "heldout2_boundary_verbs": len(h2_verbs), "heldout2_boundary_verbs_supplied_by_teacher": sorted(h2_verbs & para_verbs),
                 "n_strict": len(strict), "arms": {}}
    for name, extra in (("a0", []), ("hand90", hand), ("hand90_para", hand + para)):
        s = LinearStudent().fit(base + strip(extra), val)
        pred = s.predict([r["input"] for r in h2])
        c = [int(p == r["target"]) for p, r in zip(pred, h2)]
        c1 = [int(p == r["target"]) for p, r in zip(s.predict([r["input"] for r in h1]), h1)]
        out: dict = {"n_extra": len(extra), "wd": s.wd, "val_acc": round(100 * s.val_acc, 2), "correct": {"heldout2": c, "heldout1": c1}, "acc": {}}
        out["acc"]["heldout2"] = round(100 * sum(c) / len(c), 2)
        for part in ("boundary", "regression"):
            ix = [i for i, r in enumerate(h2) if r["part"] == part]
            out["correct"][f"heldout2_{part}"] = [c[i] for i in ix]
            out["acc"][f"heldout2_{part}"] = round(100 * sum(c[i] for i in ix) / len(ix), 2)
        out["correct"]["heldout2_strict"] = [c[i] for i in strict]
        out["acc"]["heldout2_strict"] = round(100 * sum(c[i] for i in strict) / max(len(strict), 1), 2)
        out["acc"]["heldout1"] = round(100 * sum(c1) / len(c1), 2)
        grp = collections.defaultdict(lambda: [0, 0])
        for x, r in zip(c, h2):
            grp[r["kind"]][0] += x
            grp[r["kind"]][1] += 1
        out["by_kind"] = {k: f"{a}/{n}" for k, (a, n) in grp.items()}
        out["errors"] = [{"input": r["input"], "gold": r["label"], "pred": p} for p, r, x in zip(pred, h2, c) if not x]
        res["arms"][name] = out
        print(name, out["acc"], out["by_kind"], flush=True)
    A = res["arms"]
    sets = ("heldout2", "heldout2_boundary", "heldout2_regression", "heldout2_strict", "heldout1")
    res["mcnemar_para_vs_hand90"] = {k: mcnemar(A["hand90"]["correct"][k], A["hand90_para"]["correct"][k]) for k in sets}
    res["mcnemar_para_vs_a0"] = {k: mcnemar(A["a0"]["correct"][k], A["hand90_para"]["correct"][k]) for k in sets}
    (R / "stage10.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("mcnemar_para_vs_hand90", "mcnemar_para_vs_a0", "n_strict", "heldout2_boundary_verbs_supplied_by_teacher")}))


if __name__ == "__main__":
    main()
