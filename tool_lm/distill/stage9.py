"""Stage 9: more power for a0 vs hand90 on a second frozen held-out test (200 items, 160 boundary).

Fixed in advance:
  primary   = exact two-sided McNemar, hand90 vs a0, on all 200 held-out-v2 items, alpha 0.05
  secondary = boundary part, regression part, per kind; pooled held-out v1 + v2 (320 items) McNemar
Arms are the stage-8 a0 and hand90 (same base data, wd picked on val). Held-out v2 is scored once per arm.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

import torch

from tool_lm.distill.boundary_set import build as build_boundary
from tool_lm.distill.linear import LinearStudent, load_rows
from tool_lm.distill.stage3 import D, S1, strip
from tool_lm.distill.stage7 import S5, mcnemar

R = Path("runs/distill_s9_power")
HELD2 = R / "test_boundary_heldout2.frozen.jsonl"
HELD2_SHA = "fdc1625775236c6356144163bb618874e71744a5d7fc55952790926bbeae190e"
HELD1 = Path("runs/distill_s8_heldout/test_boundary_heldout.frozen.jsonl")
HELD1_SHA = "0d0c4f73a8cb83e891686964988fe0e3c45e9a6e6cf1b6d49d4f0c7806608a89"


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
    res: dict = {"heldout2_sha256": HELD2_SHA, "arms": {}}
    for name, extra in (("a0", []), ("hand90", build_boundary())):
        s = LinearStudent().fit(base + strip(extra), val)
        pred = s.predict([r["input"] for r in h2])
        c = [int(p == r["target"]) for p, r in zip(pred, h2)]
        c1 = [int(p == r["target"]) for p, r in zip(s.predict([r["input"] for r in h1]), h1)]
        out: dict = {"wd": s.wd, "val_acc": round(100 * s.val_acc, 2), "correct": {"heldout2": c, "heldout1": c1}, "acc": {}}
        out["acc"]["heldout2"] = round(100 * sum(c) / len(c), 2)
        for part in ("boundary", "regression"):
            ix = [i for i, r in enumerate(h2) if r["part"] == part]
            out["correct"][f"heldout2_{part}"] = [c[i] for i in ix]
            out["acc"][f"heldout2_{part}"] = round(100 * sum(c[i] for i in ix) / len(ix), 2)
        out["acc"]["heldout1_check"] = round(100 * sum(c1) / len(c1), 2)
        out["correct"]["pooled_320"] = c1 + c
        out["acc"]["pooled_320"] = round(100 * sum(c1 + c) / 320, 2)
        grp = collections.defaultdict(lambda: [0, 0])
        for x, r in zip(c, h2):
            grp[r["kind"]][0] += x
            grp[r["kind"]][1] += 1
        out["by_kind"] = {k: f"{a}/{n}" for k, (a, n) in grp.items()}
        out["errors"] = [{"input": r["input"], "gold": r["label"], "pred": p} for p, r, x in zip(pred, h2, c) if not x]
        res["arms"][name] = out
        print(name, out["acc"], out["by_kind"], flush=True)
    a, b = res["arms"]["a0"]["correct"], res["arms"]["hand90"]["correct"]
    res["mcnemar_hand90_vs_a0"] = {k: mcnemar(a[k], b[k]) for k in ("heldout2", "heldout2_boundary", "heldout2_regression", "pooled_320")}
    (R / "stage9.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["mcnemar_hand90_vs_a0"]))


if __name__ == "__main__":
    main()
