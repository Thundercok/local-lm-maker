"""Stage 4: scale the teacher-written pool. Linear student on orig + para + k random items of (pool1 + pool2).

Writes <out-dir>/curve_<ks>.json with per-arm accuracy (ID, OOD, strict-v2, strict-v3) and per-item correctness.
strict-v3 = OOD items none of whose novel words occur in any teacher data (stage1 + pool1 + pool2).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from tool_lm.distill.linear import LinearStudent, load_rows
from tool_lm.distill.stage3 import D, S1, S2, evaluate, strip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ks", required=True)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--pool2", default="runs/distill_s4_scale/explore/pool.jsonl")
    ap.add_argument("--audit3", default="runs/distill_s4_scale/audit_s3.json")
    ap.add_argument("--out-dir", default="runs/distill_s4_scale")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    orig, val = strip(load_rows(D / "train.jsonl")), load_rows(D / "val.jsonl")
    para = strip(load_rows(S1 / "teacher/paraphrases.jsonl"))
    pool = strip(load_rows(S2 / "explore/pool.jsonl")) + strip(load_rows(Path(args.pool2)))
    tests = {sp: load_rows(D / f"{sp}.jsonl") for sp in ("test_id", "test_ood")}
    strict = {
        "test_ood_strict_v2": json.loads((S2 / "audit_s2.json").read_text())["strict_subset_idx"],
        "test_ood_strict_v3": json.loads(Path(args.audit3).read_text())["strict_subset_idx"],
    }
    res: dict = {"n_pool_total": len(pool), "arms": {}}
    for k in [int(x) for x in args.ks.split(",")]:
        k = min(k, len(pool))
        for d in range(args.draws):
            idx = random.Random(100 + d).sample(range(len(pool)), k)
            t = time.time()
            s = LinearStudent().fit(orig + para + [pool[i] for i in idx], val)
            r = evaluate(s, tests, strict)
            r.update({"k": k, "draw": d, "fit_s": round(time.time() - t, 1)})
            res["arms"][f"k{k}_d{d}"] = r
            print(f"k{k}_d{d}", r["acc"], flush=True)
            if k in (0, len(pool)):
                break
    Path(args.out_dir, f"curve_{args.ks.replace(',', '-')}.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
