"""Aggregate a two-arm experiment over seeds: mean ± sd per split, and a paired item-level bootstrap CI.

Per item, correctness is averaged over seeds within each arm; the difference (arm2 - arm1) is bootstrapped over
items (paired, same items in both arms), which keeps item difficulty matched and uses all seeds.

  python -m tool_lm.distill.aggregate --arm "B=runs/X/B_steps,runs/X/B_steps_s43" --arm "C=..." \
      --audit runs/X/audit.json --out runs/X/aggregate.json
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path


def correct(run: Path, split: str) -> list[float]:
    return [float(json.loads(l)["pred"] == json.loads(l)["gold"]) for l in (run / "eval" / f"{split}_records.jsonl").open() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", action="append", required=True, help='"NAME=dir1,dir2,..." (exactly two arms)')
    ap.add_argument("--audit", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()
    arms = []
    for a in args.arm:
        name, _, dirs = a.partition("=")
        arms.append((name, [Path(d) for d in dirs.split(",")]))
    assert len(arms) == 2, "need exactly two arms"
    strict = json.loads(Path(args.audit).read_text())["strict_subset_idx"]
    subsets = {
        "test_id": ("test_id", None),
        "test_ood": ("test_ood", None),
        "test_ood_strict": ("test_ood", strict),
        "test_ood_covered": ("test_ood", sorted(set(range(300)) - set(strict))),
    }
    rng = random.Random(0)
    res: dict = {"arms": {n: [str(d) for d in ds] for n, ds in arms}, "subsets": {}}
    for sname, (split, idx) in subsets.items():
        per_arm = {}
        for name, dirs in arms:
            runs = [correct(d, split) for d in dirs]
            if idx is not None:
                runs = [[r[i] for i in idx] for r in runs]
            accs = [100 * sum(r) / len(r) for r in runs]
            per_item = [sum(col) / len(col) for col in zip(*runs)]
            per_arm[name] = {"seed_acc": [round(a, 2) for a in accs], "mean": round(statistics.fmean(accs), 2),
                             "sd": round(statistics.stdev(accs), 2) if len(accs) > 1 else None, "per_item": per_item}
        (n1, a1), (n2, a2) = per_arm.items()
        diffs = [y - x for x, y in zip(a1["per_item"], a2["per_item"])]
        n = len(diffs)
        boots = sorted(100 * sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(args.boot))
        point = 100 * sum(diffs) / n
        res["subsets"][sname] = {
            "n": n,
            **{k: {kk: vv for kk, vv in v.items() if kk != "per_item"} for k, v in per_arm.items()},
            f"diff_{n2}_minus_{n1}": round(point, 2),
            "ci95": [round(boots[int(0.025 * args.boot)], 2), round(boots[int(0.975 * args.boot)], 2)],
            "p_boot_two_sided": round(min(1.0, 2 * min(sum(b <= 0 for b in boots), sum(b >= 0 for b in boots)) / args.boot), 4),
        }
        r = res["subsets"][sname]
        print(f"{sname:17} n={n:3} {n1}={a1['mean']:.2f}±{a1['sd']} {n2}={a2['mean']:.2f}±{a2['sd']}  diff={point:+.2f} CI95={r['ci95']} p={r['p_boot_two_sided']}")
    Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
