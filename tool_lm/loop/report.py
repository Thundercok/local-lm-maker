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

FIELDS = ("run", "mode", "seed", "seed_size", "round", "test_id_exact", "test_new_domain_exact", "test_heldout_exact",
          "anchor_exact", "human_labels_cum", "work_error_pct", "new_domain_share", "label_precision_pct", "promoted",
          "elapsed_s")


def load(root: Path) -> list[dict]:
    rows = []
    for f in sorted(root.glob("*/*/rounds.jsonl")):
        name = f"{f.parent.parent.name}/{f.parent.name}"
        for line in f.read_text().splitlines():
            if line.strip():
                rows.append(_compat({"run": name, **json.loads(line)}))
    return rows


def _compat(row: dict) -> dict:
    """Runs written before the held-out split call the old test_ood score test_ood_exact."""
    if "test_ood_exact" in row and "test_new_domain_exact" not in row:
        row["test_new_domain_exact"] = row.pop("test_ood_exact")
    row.setdefault("test_heldout_exact", None)
    return row


# What each score measures in the loop (TL-01).
_LABEL = {
    "test_heldout_exact": "test_heldout_exact (held-out OOD: templates and word pools the stream never uses)",
    "test_new_domain_exact": "test_new_domain_exact (test_ood.jsonl: shares templates with the stream's new-domain requests, not OOD)",
}
METRICS = ("test_heldout_exact", "test_new_domain_exact")

# two-sided 95% Student t quantiles, df = n - 1
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def _ms(vals: list[float]) -> str:
    """mean ± sample sd over seeds, always with n so a single-seed cell cannot pass for a mean."""
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{vals[0]:.1f} (n=1)"
    return f"{statistics.fmean(vals):.1f} ± {statistics.stdev(vals):.1f} (n={len(vals)})"


def paired_vs(rows: list[dict], mode: str, ref: str, metric: str = "test_heldout_exact") -> dict | None:
    """Final-round per-seed difference mode - ref on the same seed; None unless >= 2 shared seeds."""
    last = {}
    for r in rows:
        if r["run"].startswith("main/") and r["mode"] in (mode, ref):
            k = (r["mode"], r["seed"])
            if k not in last or r["round"] > last[k]["round"]:
                last[k] = r
    seeds = sorted({s for (m, s) in last if m == mode} & {s for (m, s) in last if m == ref})
    seeds = [s for s in seeds if last[(mode, s)].get(metric) is not None and last[(ref, s)].get(metric) is not None]
    if len(seeds) < 2:
        return None
    d = [last[(mode, s)][metric] - last[(ref, s)][metric] for s in seeds]
    m, sd = statistics.fmean(d), statistics.stdev(d)
    half = _T95.get(len(d) - 1, 1.96) * sd / len(d) ** 0.5
    return {"n": len(d), "diffs": d, "mean": m, "sd": sd, "ci95": (m - half, m + half)}


def _v(x: float | None) -> str:
    return "-" if x is None else str(x)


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
    md = ["# loop results (mean ± sample sd over seeds, n = seeds; constrained exact %)", "",
          "test_new_domain (test_ood.jsonl) shares templates and entity pools with the stream's new-domain requests,",
          "so for every mode that trains on the stream it measures adaptation to the drift, not out-of-distribution",
          "generalisation. test_heldout uses a template and word-pool family the stream never draws from.", ""]
    for metric in (*METRICS, "test_id_exact", "work_error_pct", "human_labels_cum"):
        md += [f"## {_LABEL.get(metric, metric)}", "", "| round | " + " | ".join(modes) + " |", "|---" * (len(modes) + 1) + "|"]
        for rd in rounds:
            md.append(f"| {rd} | " + " | ".join(_ms([g.get(metric) for g in groups[(m, rd)]]) for m in modes) + " |")
        md.append("")
    md += ["## paired final-round difference vs teacher_only (same seeds)", "",
           "| metric | mode | n | mean diff | 95% t CI |", "|---|---|---|---|---|"]
    for metric in METRICS:
        for m in modes:
            if m == "teacher_only":
                continue
            pv = paired_vs(rows, m, "teacher_only", metric)
            md.append(f"| {metric} | {m} | - | - | needs >= 2 shared seeds |" if pv is None else
                      f"| {metric} | {m} | {pv['n']} | {pv['mean']:+.1f} | [{pv['ci95'][0]:+.1f}, {pv['ci95'][1]:+.1f}] |")
    md.append("")
    abl = [r for r in rows if r["run"].startswith("ablation/") or (r["run"].startswith("main/loop_") and r["seed"] == 0)]
    md += ["## seed-size ablation (seed 0)", "",
           "| run | round 0 heldout | final heldout | round 0 new-domain | final new-domain | final id | human labels |",
           "|---|---|---|---|---|---|---|"]
    by_run: dict[str, list[dict]] = defaultdict(list)
    for r in abl:
        by_run[r["run"]].append(r)
    for name, rs in sorted(by_run.items()):
        rs.sort(key=lambda x: x["round"])
        md.append(f"| {name} | {_v(rs[0]['test_heldout_exact'])} | {_v(rs[-1]['test_heldout_exact'])} | "
                  f"{rs[0]['test_new_domain_exact']} | {rs[-1]['test_new_domain_exact']} | {rs[-1]['test_id_exact']} | "
                  f"{rs[-1]['human_labels_cum']} |")
    (root / "summary.md").write_text("\n".join(md) + "\n")

    # PGFPlots: each test score vs round, and vs cumulative human labels (means over seeds)
    def series(x_key: str, metric: str) -> str:
        out = []
        for m in modes:
            pts = []
            for rd in rounds:
                g = [r for r in groups[(m, rd)] if r.get(metric) is not None]
                if g:
                    pts.append((statistics.fmean(r[x_key] for r in g) if x_key != "round" else rd,
                                statistics.fmean(r[metric] for r in g)))
            if pts:
                coords = " ".join(f"({x:.1f},{y:.2f})" for x, y in pts)
                out.append(f"\\addplot coordinates {{{coords}}};\n\\addlegendentry{{{m.replace('_', ' ')}}}")
        return "\n".join(out)

    def axes(metric: str) -> str:
        label = metric.replace("_exact", "").replace("_", "\\_")
        return (
            f"\\begin{{tikzpicture}}\\begin{{axis}}[xlabel={{round}},ylabel={{{label} exact (\\%)}},legend pos=south east,width=8cm]\n"
            f"{series('round', metric)}\n\\end{{axis}}\\end{{tikzpicture}}\n"
            f"\\begin{{tikzpicture}}\\begin{{axis}}[xlabel={{cumulative human labels}},ylabel={{{label} exact (\\%)}},xmode=log,legend pos=south east,width=8cm]\n"
            f"{series('human_labels_cum', metric).replace('(0.0,', '(1.0,')}\n\\end{{axis}}\\end{{tikzpicture}}\n"
        )

    tex = ("\\documentclass{standalone}\n\\usepackage{pgfplots}\n\\pgfplotsset{compat=1.18}\n\\begin{document}\n"
           + "".join(axes(m) for m in METRICS if any(r.get(m) is not None for r in rows)) + "\\end{document}\n")
    (root / "curves.tex").write_text(tex)
    print((root / "summary.md").read_text())


if __name__ == "__main__":
    main()
