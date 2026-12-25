"""Scaling figure for stage 4: linear student accuracy vs teacher-written requests added (mean ± sd over draws)."""

from __future__ import annotations

import glob
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("runs/distill_s4_scale")
arms = {}
for f in glob.glob(str(R / "curve_*.json")):
    arms.update(json.loads(Path(f).read_text())["arms"])
ks = sorted({v["k"] for v in arms.values()})
SUBS = [("test_ood", "OOD (n=300)", "#257de0"), ("test_ood_strict_v2", "OOD strict-v2 (n=69)", "#f47230"), ("test_ood_strict_v3", "OOD strict-v3 (n=51)", "#00b894"), ("test_id", "ID (n=300)", "#6a4ce2")]
summary = {}
fig, ax = plt.subplots(figsize=(9, 5))
for key, lab, col in SUBS:
    m = [statistics.mean(v["acc"][key] for v in arms.values() if v["k"] == k) for k in ks]
    sd = [statistics.pstdev([v["acc"][key] for v in arms.values() if v["k"] == k]) for k in ks]
    summary[key] = {k: (round(a, 2), round(b, 2)) for k, a, b in zip(ks, m, sd)}
    ax.plot(ks, m, color=col, lw=2, marker="o", ms=8, mec="white", mew=2)
    ax.fill_between(ks, [a - b for a, b in zip(m, sd)], [a + b for a, b in zip(m, sd)], color=col, alpha=0.12, lw=0)
    ax.annotate(lab, (ks[-1], m[-1]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color="#333")
t = json.loads((R / "teacher_ceiling_test_ood.stats.json").read_text())["accuracy_pct"]
ax.axhline(t, color="#555", ls="--", lw=1)
ax.text(ks[0], t + 0.6, f"teacher itself on OOD: {t}", fontsize=9, color="#555")
ax.axhline(85, color="#999", ls=":", lw=1)
ax.text(ks[0], 85.6, "OOD gate 85", fontsize=9, color="#777")
ax.set_xlabel("teacher-written requests added to orig + paraphrase (random subsets, 3 draws)")
ax.set_ylabel("exact match (%), linear student")
ax.set_xlim(-100, ks[-1] * 1.32)
ax.grid(axis="y", color="#e5e5e5")
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig(R / "scaling_curve.png", dpi=150)
(R / "scaling_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary))
