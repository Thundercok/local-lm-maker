"""Figures for a distillation experiment: learning curves and a results bar chart (static PNG, light mode).

Usage:
  python -m tool_lm.distill.plot --out-dir runs/X/figs \
      --run "A base=runs/X/A" --run "C teacher=runs/X/C" \
      --linear "Linear=runs/X/linear_orig.json"

--run "label=dir1,dir2" (several dirs = seeds, bars show mean ± sd). Dirs need train_log.jsonl (curves) and optionally eval/score.json (bars).
--linear points at a linear_baseline JSON (bars only). Colors follow argument order, fixed per entity.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Validated default categorical palette (light), fixed order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
GATES = {"ID exact": 95.0, "OOD exact": 85.0}


def style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def parse(items: list[str]) -> list[tuple[str, list[Path]]]:
    out = []
    for it in items:
        label, _, path = it.partition("=")
        out.append((label.strip(), [Path(x.strip()) for x in path.split(",") if x.strip()]))
    return out


def curves(runs: list[tuple[str, Path, str]], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    panels = [("val_loss", "Validation loss (log)", True), ("val_exact_pct", "Validation exact match (%, 32-item subset)", False)]
    for ax, (key, title, logy) in zip(axes, panels):
        for label, dirs, color in runs:
            for k, d in enumerate(dirs):  # first seed drawn solid, extra seeds thin
                log = d / "train_log.jsonl"
                if not log.exists():
                    continue
                rows = [json.loads(l) for l in log.open() if l.strip()]
                rows = [r for r in rows if r.get(key) is not None]
                xs, ys = [r["step"] for r in rows], [r[key] for r in rows]
                ax.plot(xs, ys, color=color, linewidth=2 if k == 0 else 1, alpha=1 if k == 0 else 0.45, label=label if k == 0 else None)
                if k == 0:
                    ax.plot(xs[-1:], ys[-1:], "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=2)
        if logy:
            ax.set_yscale("log")
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
        ax.set_xlabel("training step", color=TEXT2, fontsize=9)
        style(ax)
    axes[1].legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=160)
    plt.close(fig)


def bars(entries: list[tuple[str, list[dict], str]], out: Path) -> None:
    groups = [("ID exact", "test_id"), ("OOD exact", "test_ood"), ("OOD strict subset", "test_ood_strict")]
    groups = [g for g in groups if any(g[1] in ms[0]["splits"] for _, ms, _ in entries)]
    n = len(entries)
    width = 0.8 / n
    fig, ax = plt.subplots(figsize=(max(7, 2.2 * len(groups) + 0.5 * n), 4.2))
    for j, (label, ms, color) in enumerate(entries):
        xs, ys, sds = [], [], []
        for gi, (_, key) in enumerate(groups):
            vals = [m["splits"][key]["exact_match_pct"] for m in ms if key in m["splits"]]
            if vals:
                xs.append(gi - 0.4 + width * (j + 0.5))
                ys.append(statistics.fmean(vals))
                sds.append(statistics.stdev(vals) if len(vals) > 1 else 0.0)
        name = label + (f" ({len(ms)} seeds, mean \u00b1 sd)" if len(ms) > 1 else "")
        ax.bar(xs, ys, width=width - 0.02, color=color, label=name, edgecolor="white", linewidth=2)
        if len(ms) > 1:
            ax.errorbar(xs, ys, yerr=sds, fmt="none", ecolor=TEXT, elinewidth=1, capsize=3, zorder=4)
        for x, y, sd in zip(xs, ys, sds):
            ax.text(x, y + sd + 1, f"{y:.1f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    def gate_of(name: str) -> float | None:
        return GATES.get(name) or (GATES["OOD exact"] if name.startswith("OOD") else None)

    for gi, (gname, _) in enumerate(groups):
        gate = gate_of(gname)
        if gate:
            ax.hlines(gate, gi - 0.45, gi + 0.45, colors=TEXT, linestyles="dashed", linewidth=1, zorder=3)
            if gi + 1 < len(groups) and gate_of(groups[gi + 1][0]) == gate:
                continue  # label only the last group sharing this gate
            ax.text(gi + 0.47, gate, f"gate {gate:.0f}", ha="left", va="center", fontsize=8, color=TEXT2)
    strict_n = next((ms[0]["splits"]["test_ood_strict"]["n"] for _, ms, _ in entries if "test_ood_strict" in ms[0]["splits"]), None)
    names = [g[0] + (f"\n(n={strict_n})" if g[1] == "test_ood_strict" and strict_n else "\n(n=300)") for g in groups]
    ax.set_xticks(range(len(groups)), names)
    ax.set_ylim(0, 108)
    ax.set_xlim(-0.5, len(groups) - 0.5 + 0.25)
    ax.set_ylabel("exact match, raw greedy (%)", color=TEXT2, fontsize=9)
    style(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, ncol=min(n, 2), loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(out / "results.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--run", action="append", default=[])
    ap.add_argument("--linear", action="append", default=[])
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = [(l, p, SERIES[i % len(SERIES)]) for i, (l, p) in enumerate(parse(args.run))]
    lin = [(l, p, SERIES[(len(runs) + i) % len(SERIES)]) for i, (l, p) in enumerate(parse(args.linear))]
    curves(runs, out)
    entries = [(l, [json.loads((d / "eval" / "score.json").read_text()) for d in ds if (d / "eval" / "score.json").exists()], c) for l, ds, c in runs]
    entries += [(l, [json.loads(d.read_text()) for d in ds if d.exists()], c) for l, ds, c in lin]
    entries = [e for e in entries if e[1]]
    if entries:
        bars(entries, out)
    print("wrote", sorted(x.name for x in out.glob("*.png")))


if __name__ == "__main__":
    main()
