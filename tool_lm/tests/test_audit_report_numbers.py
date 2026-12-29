"""Audit: recompute every statistic that docs/REPORT.md and docs/RECIPE.md print and that can be
recomputed from the text alone, and pin what the loop report's '±' means.

Raw per-stage results live in git-ignored runs/, so only internal consistency can be checked here.
"""

import json
import math
import re
import statistics
from pathlib import Path

import pytest

from tool_lm.loop import report as loop_report

DOCS = [Path("docs/REPORT.md"), Path("docs/RECIPE.md")]
MCN = re.compile(r"(\d+)/(\d+), p = ([0-9.]+(?:e-?\d+)?)")
MSD = re.compile(r"\| ([^|]+?) \| (\d+\.\d+) ± (\d+\.\d+) \[(\d+\.?\d*)–(\d+\.?\d*)\]")


def exact_mcnemar(fixed: int, broken: int) -> float:
    m = fixed + broken
    if m == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(m, i) for i in range(min(fixed, broken) + 1)) / 2**m)


def _sig(x: str) -> int:
    mant = x.split("e")[0].replace(".", "").lstrip("0")
    return max(1, len(mant))


def _cells():
    for doc in DOCS:
        for ln, line in enumerate(doc.read_text(encoding="utf-8").splitlines(), 1):
            for m in MCN.finditer(line):
                yield f"{doc}:{ln}", int(m.group(1)), int(m.group(2)), m.group(3)


@pytest.mark.parametrize("where,fixed,broken,p", list(_cells()))
def test_every_mcnemar_p_matches_its_counts(where, fixed, broken, p):
    got = exact_mcnemar(fixed, broken)
    want = float(p.rstrip("."))
    tol = 10 ** (math.floor(math.log10(want)) - _sig(p.rstrip(".")) + 1) if want > 0 else 1e-12
    assert abs(got - want) <= tol, f"{where}: {fixed}/{broken} gives p={got:.3g}, doc says {p}"


def _msd_rows():
    for doc in DOCS:
        for ln, line in enumerate(doc.read_text(encoding="utf-8").splitlines(), 1):
            m = MSD.search(line)
            if m:
                yield f"{doc}:{ln}", float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5))


@pytest.mark.xfail(strict=True, reason="TL-04: the stage 18/19 tables still print the population sd copied from git-ignored "
                   "runs/; the code now writes the sample sd and the docs say so in a note. Regenerate the tables from runs.")
@pytest.mark.parametrize("where,mean,sd,lo,hi", list(_msd_rows()))
def test_seed_sd_is_sample_sd(where, mean, sd, lo, hi):
    """3 seeds: middle = 3*mean - lo - hi. The docs' sd must be the sample sd (n-1), the same
    convention as loop/report.py and distill/aggregate.py. Fails on population sd (finding TL-04)."""
    mid = 3 * mean - lo - hi
    vals = [lo, mid, hi]
    assert lo - 0.02 <= mid <= hi + 0.02, f"{where}: inconsistent mean/min/max"
    assert abs(statistics.stdev(vals) - sd) <= 0.02, (
        f"{where}: sample sd={statistics.stdev(vals):.2f}, population sd={statistics.pstdev(vals):.2f}, doc={sd}")


def test_loop_report_plus_minus_is_sample_sd_over_seeds(tmp_path: Path):
    """Recompute the loop summary from raw rounds.jsonl: '±' = statistics.stdev over seeds at a round."""
    vals = {"loop": [55.0, 60.0, 62.67], "teacher_only": [56.33]}
    for mode, xs in vals.items():
        for s, x in enumerate(xs):
            d = tmp_path / "main" / f"{mode}_seed300_s{s}"
            d.mkdir(parents=True)
            rows = [{"round": r, "mode": mode, "seed": s, "seed_size": 300, "test_id_exact": 0.0,
                     "test_ood_exact": x if r == 8 else 0.0, "anchor_exact": 0.0, "human_labels_cum": 0,
                     "work_error_pct": 0.0} for r in range(0, 9)]
            (d / "rounds.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    import sys
    sys.argv = ["report", "--out-root", str(tmp_path)]
    loop_report.main()
    md = (tmp_path / "summary.md").read_text()
    # rows written with the pre-held-out key test_ood_exact are reported under test_new_domain_exact
    section = md.split("## test_new_domain_exact", 1)[1]
    row8 = next(l for l in section.splitlines() if l.startswith("| 8 |"))
    m = statistics.fmean(vals["loop"])
    s = statistics.stdev(vals["loop"])
    assert f"{m:.1f} ± {s:.1f} (n=3)" in row8
    # a single-seed arm must say n=1 so it cannot pass for a mean
    assert "| 56.3 (n=1) |" in row8 + " "


def test_headline_numbers_have_committed_raw_results():
    """REPORT.md and RECIPE.md cite git-ignored runs/ files. Each claim needs its file in the committed results/
    snapshot (finding TL-03; `python -m tool_lm.distill.snapshot`). A local runs/ copy does not count."""
    cited = sorted({c for doc in DOCS for c in re.findall(r"`(runs/[^`]+)`", doc.read_text(encoding="utf-8"))})
    assert cited, "expected the docs to cite runs/ files"
    missing = [c for c in cited if not Path(c.replace("runs/", "results/", 1)).exists()]
    assert not missing, f"{len(missing)} cited result files are not in the repo: {missing[:5]}"


def test_distill_stages_write_the_sample_sd():
    """TL-04 regressed once (stages 21 and 22 went back to pstdev): every stage from 18 on writes the
    sample sd over seeds, the convention of loop/report.py and distill/aggregate.py."""
    offenders = []
    for path in sorted(Path("tool_lm/distill").glob("stage*.py")):
        m = re.match(r"stage(\d+)", path.stem)
        if m and int(m.group(1)) >= 18 and "pstdev" in path.read_text(encoding="utf-8"):
            offenders.append(path.name)
    assert offenders == []
