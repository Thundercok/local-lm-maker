"""Stage-3 report: paired McNemar tests for the ablation, and the selection-curve figure.

  python -m tool_lm.distill.stage3_report --dir runs/distill_s3_linear
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = {"random": "#257de0", "uncertain": "#f47230", "errors": "#00b894"}
SUBS = [("test_ood", "OOD (n=300)"), ("test_ood_strict_v2", "OOD strict-v2 (n=69)"), ("test_id", "ID (n=300)")]


def mcnemar(a: list[int], b: list[int]) -> tuple[int, int, float]:
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)  # b fixes
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)  # b breaks
    n = n01 + n10
    p = min(1.0, 2 * sum(comb(n, i) for i in range(0, min(n01, n10) + 1)) / 2**n) if n else 1.0
    return n01, n10, p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default="runs/distill_s3_linear")
    args = ap.parse_args()
    d = Path(args.dir)
    A = json.loads((d / "A.json").read_text())
    s2 = json.loads(Path("runs/distill_s2_try/audit_s2.json").read_text())["strict_subset_idx"]
    rep: dict = {"ablation": {k: v["acc"] for k, v in A["arms"].items()}, "deploy": A["deploy"], "mcnemar": {}}
    pairs = [("orig", "orig+para"), ("orig", "orig+pool"), ("orig+para", "orig+pool"), ("orig+para", "orig+para+pool"), ("orig", "orig+para+pool")]
    for x, y in pairs:
        cx, cy = A["arms"][x]["correct"], A["arms"][y]["correct"]
        r = {}
        for sp in ("test_id", "test_ood"):
            r[sp] = dict(zip(("fixed", "broken", "p"), mcnemar(cx[sp], cy[sp])))
        r["test_ood_strict_v2"] = dict(zip(("fixed", "broken", "p"), mcnemar([cx["test_ood"][i] for i in s2], [cy["test_ood"][i] for i in s2])))
        rep["mcnemar"][f"{x} -> {y}"] = r

    arms: dict = {}
    for f in glob.glob(str(d / "B_*.json")):
        B = json.loads(Path(f).read_text())
        rep["student0"] = B["student0"]
        arms.update(B["arms"])
    curve: dict = {}
    for name, v in arms.items():
        curve.setdefault(v["strategy"], {}).setdefault(v["k"], []).append(v["acc"])
    base = rep["ablation"]["orig+para"]
    summ: dict = {}
    for st, ks in curve.items():
        summ[st] = {k: {s: (round(statistics.mean(a[s] for a in L), 2), round(statistics.stdev([a[s] for a in L]), 2) if len(L) > 1 else 0.0)
                        for s, _ in SUBS} for k, L in sorted(ks.items())}
    rep["curve"] = summ
    rep["errors_in_uncertain"] = {v["k"]: v["errors_in_sel"] for v in arms.values() if v["strategy"] == "uncertain"}
    (d / "report.json").write_text(json.dumps(rep, indent=2))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, (s, title) in zip(axes, SUBS):
        for st in ("random", "uncertain", "errors"):
            ks = sorted(summ[st])
            m = [0] + ks
            ys = [base[s]] + [summ[st][k][s][0] for k in ks]
            ax.plot(m, ys, color=COL[st], lw=2, marker="o", ms=8, mec="white", mew=2, label=st + (" (mean of 5 draws, ±sd)" if st == "random" else ""))
            if st == "random":
                sd = [0] + [summ[st][k][s][1] for k in ks]
                ax.fill_between(m, [y - e for y, e in zip(ys, sd)], [y + e for y, e in zip(ys, sd)], color=COL[st], alpha=0.12, lw=0)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("pool items added (teacher-labeled requests)")
        ax.grid(axis="y", color="#e5e5e5")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("exact match (%)")
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("Linear student: adding teacher-written requests to orig+paraphrase (k=0)", fontsize=12)
    fig.tight_layout()
    fig.savefig(d / "selection_curve.png", dpi=150)
    print(json.dumps({k: v for k, v in rep.items() if k != "curve"}, indent=1)[:3000])
    for st in summ:
        print(st, {k: (v["test_ood"][0], v["test_ood_strict_v2"][0]) for k, v in summ[st].items()})


if __name__ == "__main__":
    main()
