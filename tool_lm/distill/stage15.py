"""Stage 15: a cost-based operating point for the stage-14 edit score (flag prompts likely to need file edits).

No refit: uses the stage-14 students and the stage-11 `final` student as they are. Private data stays in runs/.

Fixed before scoring:
  scores    edits_ctx and edits_text: P(yes); final_mapped: summed P(route_cheap/routine/complex); keyword rule: 0/1.
  threshold per score, on val only: the highest threshold whose val recall of edits is >= the target (70%, also 50%).
  test      the stage-13/14 frozen test (sha checked), same targets as stage 14. This is the test's second use for these
            models (stage 14 scored them at argmax); nothing is tuned on it.
  report    flag rate, recall, precision, and lift = precision / base rate; bootstrap 95% CI (2,000 draws, seed 15) of the
            precision difference ctx - final_mapped at the 70% target.

  python -m tool_lm.distill.stage15
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from tool_lm.distill.linear import LinearStudent
from tool_lm.distill.real_sample import find_previous, previous_replies
from tool_lm.distill.spec import target_to_label
from tool_lm.distill.stage12 import REPO, STATE, pct, runlog
from tool_lm.distill.stage13 import load_split
from tool_lm.distill.stage14 import R as S14
from tool_lm.distill.stage14 import rule, targets, with_ctx

R = Path("runs/distill_s15_threshold")
TARGETS = (0.7, 0.5)


def pick(scores: list[float], y: list[int], target: float) -> float:
    """Highest threshold t with recall(score >= t) >= target on these items."""
    pos = sorted((s for s, v in zip(scores, y) if v), reverse=True)
    k = max(1, math.ceil(target * len(pos) - 1e-9))
    return pos[k - 1]


def stats(flag: list[int], y: list[int]) -> dict:
    tp = sum(f and v for f, v in zip(flag, y))
    base = sum(y) / len(y)
    prec = tp / sum(flag) if sum(flag) else None
    return {"flag_pct": pct(sum(flag), len(flag)), "recall_pct": pct(tp, sum(y)), "precision_pct": None if prec is None else round(100 * prec, 2),
            "lift": None if prec is None else round(prec / base, 2), "tp": tp, "flagged": sum(flag)}


def main() -> None:
    R.mkdir(parents=True, exist_ok=True)
    rl = runlog()
    idx = previous_replies(STATE / "sessions")
    data = {p: targets(load_split(p), rl) for p in ("val", "test")}
    for xs in data.values():
        for x in xs:
            x["ctx_text"] = with_ctx(x, find_previous({"timestamp": x["t"], "prompt_snippet": x["prompt"]}, idx))
    y = {p: [int(x["edits"] == "yes") for x in v] for p, v in data.items()}
    fin = LinearStudent.load(Path("runs/distill_s12_real/student_final.pt"))
    repo_ix = [i for i, t in enumerate(fin.labels) if target_to_label(t) in REPO]
    scorers = {}
    for name, key in (("edits_ctx", "ctx_text"), ("edits_text", "prompt")):
        s = LinearStudent.load(S14 / f"student_{name}.pt")
        yes = s.labels.index("yes")
        scorers[name] = lambda xs, s=s, key=key, yes=yes: s.proba([x[key] for x in xs])[:, yes].tolist()
    scorers["final_mapped"] = lambda xs: fin.proba([x["prompt"] for x in xs])[:, repo_ix].sum(1).tolist()
    sc = {n: {p: f(data[p]) for p in data} for n, f in scorers.items()}
    res: dict = {"n": {p: len(v) for p, v in data.items()}, "edits": {p: sum(v) for p, v in y.items()},
                 "base_rate_test_pct": pct(sum(y["test"]), len(y["test"])), "points": {}}
    flags = {}
    for target in TARGETS:
        tk = f"recall{int(100 * target)}"
        res["points"][tk] = {}
        for n in scorers:
            t = pick(sc[n]["val"], y["val"], target)
            fv = [int(s >= t) for s in sc[n]["val"]]
            ft = [int(s >= t) for s in sc[n]["test"]]
            flags[(tk, n)] = ft
            res["points"][tk][n] = {"threshold": round(t, 4), "val": stats(fv, y["val"]), "test": stats(ft, y["test"])}
    kw = {p: [rule(x) for x in data[p]] for p in data}
    res["keyword_rule"] = {"val": stats(kw["val"], y["val"]), "test": stats(kw["test"], y["test"])}
    res["flag_all"] = {"test": stats([1] * len(y["test"]), y["test"])}
    # bootstrap: precision difference ctx - final_mapped at recall70
    a, b, yt = flags[("recall70", "edits_ctx")], flags[("recall70", "final_mapped")], y["test"]
    rng, diffs = random.Random(15), []
    for _ in range(2000):
        ii = [rng.randrange(len(yt)) for _ in yt]
        pa = sum(a[i] and yt[i] for i in ii) / max(1, sum(a[i] for i in ii))
        pb = sum(b[i] and yt[i] for i in ii) / max(1, sum(b[i] for i in ii))
        diffs.append(pa - pb)
    diffs.sort()
    res["precision_diff_ctx_minus_final_recall70_ci95_pts"] = [round(100 * diffs[50], 2), round(100 * diffs[1949], 2)]
    (R / "stage15.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
