"""Stage 5: spec v2 vs spec v3 labels for the teacher-written pools, linear student, scored on the frozen fresh OOD test.

Arms (all = orig + paraphrases + pools; only pool labels differ):
  v2          pool labels as kept under spec v2
  v3_relabel  pool target = spec-v3 teacher label (unparsed dropped)
  v3_filter   keep pool items whose spec-v3 label equals the v2 label
Fresh test is scored once per arm. Old test_ood is reported but was used to find the weak boundaries.
"""

from __future__ import annotations

import argparse
import collections
import json
from math import comb
from pathlib import Path

import torch

from tool_lm.distill.linear import LinearStudent, load_rows
from tool_lm.distill.spec import label_to_target, target_to_label
from tool_lm.distill.stage3 import D, S1, strip

R = Path("runs/distill_s5_spec")


def mcnemar(a: list[int], b: list[int]) -> dict:
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n = n01 + n10
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(n01, n10) + 1)) / 2**n) if n else 1.0
    return {"fixed": n01, "broken": n10, "p": p}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    orig, val = strip(load_rows(D / "train.jsonl")), load_rows(D / "val.jsonl")
    para = strip(load_rows(S1 / "teacher/paraphrases.jsonl"))
    lab = load_rows(R / "pools_v3_labels.jsonl")
    pools_v2 = load_rows(R / "pools_v2.jsonl")
    assert [r["input"] for r in lab] == [r["input"] for r in pools_v2]
    arms = {
        "v2": strip(pools_v2),
        "v3_relabel": [{"input": r["input"], "target": label_to_target(r["teacher_label"])} for r in lab if r["teacher_label"]],
        "v3_filter": [{"input": p["input"], "target": p["target"]} for p, r in zip(pools_v2, lab) if r["teacher_label"] == target_to_label(p["target"])],
    }
    fresh = load_rows(R / "test_ood_fresh.frozen.jsonl")
    strict = json.loads((R / "audit_fresh.json").read_text())["strict_subset_idx"]
    tests = {"fresh_ood": fresh, "test_id": load_rows(D / "test_id.jsonl"), "old_test_ood": load_rows(D / "test_ood.jsonl")}
    G = lambda l: "command" if l.startswith("/") else l
    res: dict = {"n_pool": {k: len(v) for k, v in arms.items()},
                 "pool_label_changes_v2_to_v3": dict(collections.Counter(
                     f"{target_to_label(p['target'])} -> {r['teacher_label']}" for p, r in zip(pools_v2, lab)
                     if r["teacher_label"] != target_to_label(p["target"])).most_common(15)),
                 "arms": {}}
    for name, pool in arms.items():
        s = LinearStudent().fit(orig + para + pool, val)
        s.save(R / f"linear_{name}.pt")
        out: dict = {"n_train": len(orig) + len(para) + len(pool), "wd": s.wd, "acc": {}, "correct": {}}
        for sp, rows in tests.items():
            pred = s.predict([r["input"] for r in rows])
            c = [int(p == r["target"]) for p, r in zip(pred, rows)]
            out["correct"][sp] = c
            out["acc"][sp] = round(100 * sum(c) / len(c), 2)
        c = out["correct"]["fresh_ood"]
        out["acc"]["fresh_strict"] = round(100 * sum(c[i] for i in strict) / len(strict), 2)
        grp = collections.defaultdict(lambda: [0, 0])
        for x, r in zip(c, fresh):
            grp[G(r["fresh_label"])][0] += x
            grp[G(r["fresh_label"])][1] += 1
        out["fresh_by_group"] = {k: f"{a}/{n}" for k, (a, n) in grp.items()}
        res["arms"][name] = out
        print(name, out["acc"], out["fresh_by_group"], flush=True)
    for name in ("v3_relabel", "v3_filter"):
        res[f"mcnemar_v2_vs_{name}"] = {sp: mcnemar(res["arms"]["v2"]["correct"][sp], res["arms"][name]["correct"][sp]) for sp in tests}
        print(name, res[f"mcnemar_v2_vs_{name}"], flush=True)
    (R / "stage5.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
