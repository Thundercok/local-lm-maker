"""Aggregate loop v0 runs into a CSV, a markdown summary and PGFPlots curves.

    python -m tool_lm.loop.report --out-root runs/loop_v0
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

FIELDS = ("run", "mode", "seed", "seed_size", "round", "test_id_exact", "test_ood_exact", "anchor_exact",
          "human_labels_cum", "work_error_pct", "new_domain_share", "label_precision_pct", "promoted", "elapsed_s")


def load(root: Path) -> list[dict]:
    rows = []
    for f in sorted(root.glob("*/*/rounds.jsonl")):
        name = f"{f.parent.parent.name}/{f.parent.name}"
        for line in f.read_text().splitlines():
            if line.strip():
                rows.append({"run": name, **json.loads(line)})
    return rows


def _ms(vals: list[float]) -> str:
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{vals[0]:.1f}"
    return f"{statistics.fmean(vals):.1f} ± {statistics.stdev(vals):.1f}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", required=True)
    args = p.parse_args()
    root = Path(args.out_root)
    rows = load(root)
    with (root / "curves.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in rows:
        if r["run"].startswith("main/"):
            groups[(r["mode"], r["round"])].append(r)
    modes = [m for m in ("loop", "teacher_only", "oracle", "static") if any(k[0] == m for k in groups)]
    rounds = sorted({k[1] for k in groups})
    md = ["# loop v0 results (mean ± sd over seeds; constrained exact %)", ""]
    for metric in ("test_ood_exact", "test_id_exact", "work_error_pct", "human_labels_cum"):
        md += [f"## {metric}", "", "| round | " + " | ".join(modes) + " |", "|---" * (len(modes) + 1) + "|"]
        for rd in rounds:
            md.append(f"| {rd} | " + " | ".join(_ms([g.get(metric) for g in groups[(m, rd)]]) for m in modes) + " |")
        md.append("")
    abl = [r for r in rows if r["run"].startswith("ablation/") or (r["run"].startswith("main/loop_") and r["seed"] == 0)]
    md += ["## seed-size ablation (seed 0)", "", "| run | round 0 ood | final ood | final id | human labels |", "|---|---|---|---|---|"]
    by_run: dict[str, list[dict]] = defaultdict(list)
    for r in abl:
        by_run[r["run"]].append(r)
    for name, rs in sorted(by_run.items()):
        rs.sort(key=lambda x: x["round"])
        md.append(f"| {name} | {rs[0]['test_ood_exact']} | {rs[-1]['test_ood_exact']} | {rs[-1]['test_id_exact']} | {rs[-1]['human_labels_cum']} |")
    (root / "summary.md").write_text("\n".join(md) + "\n")

    # PGFPlots: OOD exact vs round, and vs cumulative human labels (means over seeds)
    def series(x_key: str) -> str:
        out = []
        for m in modes:
            pts = []
            for rd in rounds:
                g = groups[(m, rd)]
                pts.append((statistics.fmean(r[x_key] for r in g) if x_key != "round" else rd,
                            statistics.fmean(r["test_ood_exact"] for r in g)))
            coords = " ".join(f"({x:.1f},{y:.2f})" for x, y in pts)
            out.append(f"\\addplot coordinates {{{coords}}};\n\\addlegendentry{{{m.replace('_', ' ')}}}")
        return "\n".join(out)

    tex = (
        "\\documentclass{standalone}\n\\usepackage{pgfplots}\n\\pgfplotsset{compat=1.18}\n\\begin{document}\n"
        "\\begin{tikzpicture}\\begin{axis}[xlabel={round},ylabel={test\\_ood exact (\\%)},legend pos=south east,width=8cm]\n"
        f"{series('round')}\n\\end{{axis}}\\end{{tikzpicture}}\n"
        "\\begin{tikzpicture}\\begin{axis}[xlabel={cumulative human labels},ylabel={test\\_ood exact (\\%)},xmode=log,legend pos=south east,width=8cm]\n"
        f"{series('human_labels_cum').replace('(0.0,', '(1.0,')}\n\\end{{axis}}\\end{{tikzpicture}}\n\\end{{document}}\n"
    )
    (root / "curves.tex").write_text(tex)
    print((root / "summary.md").read_text())


if __name__ == "__main__":
    main()
