"""Stage 7: human-labelled boundary set mixed into linear-student training, scored on the frozen fresh OOD test.

Base train = orig + paraphrases + pools (spec-v2 labels), as the stage-5 `v2` arm.
Arms: 0% (no boundary), 25% and 50% of the boundary set (3 random draws each), 100%.
Fresh test is scored once per arm; nothing is selected on it (weight decay is picked on val, as before).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from math import comb
from pathlib import Path

import torch

from tool_lm.distill.boundary_set import build, leak_report
from tool_lm.distill.linear import LinearStudent, load_rows
from tool_lm.distill.stage3 import D, S1, strip

S5 = Path("runs/distill_s5_spec")
R = Path("runs/distill_s7_human")


def mcnemar(a: list[int], b: list[int]) -> dict:
    """Exact two-sided McNemar on paired 0/1 correctness (same as stage5.mcnemar)."""
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n = n01 + n10
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(n01, n10) + 1)) / 2**n) if n else 1.0
    return {"fixed": n01, "broken": n10, "p": p}

FRESH = S5 / "test_ood_fresh.frozen.jsonl"
FRESH_SHA_PREFIX = "cb8235833b3a36fb"
FRACS = (0.0, 0.25, 0.5, 1.0)
DRAWS = (0, 1, 2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    sha = hashlib.sha256(FRESH.read_bytes()).hexdigest()
    assert sha.startswith(FRESH_SHA_PREFIX), sha
    R.mkdir(parents=True, exist_ok=True)

    orig, val = strip(load_rows(D / "train.jsonl")), load_rows(D / "val.jsonl")
    para = strip(load_rows(S1 / "teacher/paraphrases.jsonl"))
    pools = strip(load_rows(S5 / "pools_v2.jsonl"))
    base = orig + para + pools
    fresh = load_rows(FRESH)
    strict = json.loads((S5 / "audit_fresh.json").read_text())["strict_subset_idx"]
    tests = {"fresh_ood": fresh, "test_id": load_rows(D / "test_id.jsonl"), "old_test_ood": load_rows(D / "test_ood.jsonl")}

    bset = build()
    corpora = {"train": [r["input"] for r in orig], "val": [r["input"] for r in val],
               "test_ood": [r["input"] for r in tests["old_test_ood"]], "test_id": [r["input"] for r in tests["test_id"]],
               "fresh": [r["input"] for r in fresh], "paraphrases": [r["input"] for r in para], "pools": [r["input"] for r in pools]}
    leak = leak_report(bset, corpora)
    assert not leak["name_hits"] and not leak["exact_dups"], leak
    bpath = R / "boundary_set.jsonl"
    text = "".join(json.dumps(r, ensure_ascii=True) + "\n" for r in bset)
    bpath.write_text(text)

    G = lambda l: "command" if l.startswith("/") else l
    res: dict = {"fresh_sha256": sha, "boundary_sha256": hashlib.sha256(text.encode()).hexdigest(),
                 "n_boundary": len(bset), "boundary_kinds": dict(collections.Counter(r["kind"] for r in bset)),
                 "n_base": len(base), "leak_report": leak, "arms": {}}
    for frac in FRACS:
        for d in (DRAWS if 0 < frac < 1 else (0,)):
            k = round(frac * len(bset))
            sub = random.Random(1000 + d).sample(bset, k) if 0 < frac < 1 else bset[:k]
            name = f"b{int(frac * 100):03d}" + (f"_d{d}" if 0 < frac < 1 else "")
            s = LinearStudent().fit(base + strip(sub), val)
            out: dict = {"frac": frac, "draw": d, "n_boundary": k, "n_train": len(base) + k, "wd": s.wd,
                         "val_acc": round(100 * s.val_acc, 2), "acc": {}, "correct": {}}
            for sp, rows in tests.items():
                pred = s.predict([r["input"] for r in rows])
                c = [int(p == r["target"]) for p, r in zip(pred, rows)]
                out["correct"][sp] = c
                out["acc"][sp] = round(100 * sum(c) / len(c), 2)
            c = out["correct"]["fresh_ood"]
            out["acc"]["fresh_strict"] = round(100 * sum(c[i] for i in strict) / len(strict), 2)
            out["correct"]["fresh_strict"] = [c[i] for i in strict]
            grp = collections.defaultdict(lambda: [0, 0])
            for x, r in zip(c, fresh):
                grp[G(r["fresh_label"])][0] += x
                grp[G(r["fresh_label"])][1] += 1
            out["fresh_by_group"] = {g: f"{a}/{n}" for g, (a, n) in grp.items()}
            # fit on the boundary items themselves (sanity: did the student absorb them?)
            pb = s.predict([r["input"] for r in bset])
            out["boundary_train_acc"] = round(100 * sum(p == r["target"] for p, r in zip(pb, bset)) / len(bset), 2)
            res["arms"][name] = out
            print(name, out["acc"], out["fresh_by_group"], "bset", out["boundary_train_acc"], flush=True)
    ref = res["arms"]["b000"]["correct"]
    res["mcnemar_vs_b000"] = {n: {sp: mcnemar(ref[sp], a["correct"][sp]) for sp in ("fresh_ood", "fresh_strict", "test_id")}
                              for n, a in res["arms"].items() if n != "b000"}
    (R / "stage7.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["mcnemar_vs_b000"], indent=1))


if __name__ == "__main__":
    main()
