"""Stage 19: task-2 budget curve. How many teacher examples does the span student need, and what does each point cost?

  python -m tool_lm.distill.stage19 pool     # fix the order of the teacher pool (stage 16 pool + stage 19 pool), once
  python -m tool_lm.distill.stage19 run      # n in NS x 3 seeds; early stopping on val_hard; frozen test scored once each
  python -m tool_lm.distill.stage19 report   # mean/sd, % of teacher, McNemar vs n=0 and vs previous n, cost, plot

Rules fixed before training: same SpanBiLSTM config, seeds, max epochs, patience and val_hard checkpoint rule as stage 18.
Arms are nested prefixes of one shuffled pool (shuffle seed 19), added on top of the rule-made train set; n=0 is the baseline.
Teacher cost per arm is pro-rated: n x (teacher seconds that made the whole pool / pool size). Synthetic data only.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from tool_lm.distill import stage16 as S16
from tool_lm.distill import stage18 as S18
from tool_lm.distill import t2_span as P

OUT = Path("runs/distill_s19_t2budget")
TD_OLD, TD_NEW = S16.OUT / "teacher", OUT / "teacher"
NS = (0, 170, 335, 670, 1340, 2680)
SEEDS, CFG = S18.SEEDS, S18.CFG
POOL_SEED = 19
COST_KEYS = ("para", "new_gen", "new_label")  # teacher jobs that made the pool


def arm_sizes(pool_len: int, ns: tuple[int, ...] = NS) -> list[int]:
    """Planned sizes, the largest capped at what the pool holds (no duplicates)."""
    out: list[int] = []
    for n in ns:
        m = min(n, pool_len)
        if m not in out:
            out.append(m)
    return out


def ordered_pool(old: list[dict], new: list[dict], seed: int = POOL_SEED) -> list[dict]:
    pool = [{**r, "pool": "s16"} for r in old] + [{**r, "pool": "s19"} for r in new]
    random.Random(seed).shuffle(pool)
    return pool


def _teacher_rows(td: Path) -> list[dict]:
    return S16.rows(td / "para.jsonl") + S16.rows(td / "new_kept.jsonl")


def _teacher_secs(td: Path) -> float:
    c = json.loads((td / "cost.json").read_text())
    return sum(c.get(k, 0.0) for k in COST_KEYS)


def cmd_pool() -> None:
    if (OUT / "pool.jsonl").exists():
        raise SystemExit("pool.jsonl is fixed; refusing to overwrite")
    old, new = _teacher_rows(TD_OLD), _teacher_rows(TD_NEW)
    pool = ordered_pool(old, new)
    S16.write(OUT / "pool.jsonl", pool)
    secs = {"s16": _teacher_secs(TD_OLD), "s19": _teacher_secs(TD_NEW)}
    man = {"n_pool": len(pool), "n_s16": len(old), "n_s19": len(new), "shuffle_seed": POOL_SEED, "arms": arm_sizes(len(pool)),
           "teacher_secs": secs, "teacher_secs_per_item": round(sum(secs.values()) / len(pool), 3),
           "s19_teacher_cmds": ["t2_teacher para --seed 19 --shuffle-seed 42 --offset 220 --n-sources 220",
                                "t2_teacher new --seed 19 --offset 7 --per-kind 7"],
           "pool_sha256": S16.sha(OUT / "pool.jsonl"), "test_sha256": S16.sha(S16.TEST), "val_hard_sha256": S16.sha(S18.VH),
           "git": S16.git_hash(), "config": CFG, "seeds": SEEDS, "made_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps(man, indent=2))


def _man() -> dict[str, Any]:
    return json.loads((OUT / "manifest.json").read_text())


def check() -> None:
    S18.check()
    assert S16.sha(OUT / "pool.jsonl") == _man()["pool_sha256"], "pool changed"


def cmd_run() -> None:
    check()
    base, pool = S16.rows(S16.DATA / "train.jsonl"), S16.rows(OUT / "pool.jsonl")
    vh, test = S16.rows(S18.VH), S16.rows(S16.TEST)
    golds = [r["target"] for r in test]
    for n in _man()["arms"]:
        for seed in SEEDS:
            d = OUT / "arms" / f"n{n}_s{seed}"
            if (d / "result.json").exists():
                continue
            t0 = time.time()
            st = P.SpanBiLSTM(seed=seed, **CFG).fit(base + pool[:n], vh, d)
            fit_s = time.time() - t0
            S18.check()  # sha of test and val_hard right before the one scoring
            preds = st.predict([r["input"] for r in test])
            m, ex = S16.score(golds, preds)
            mvh, _ = S16.score([r["target"] for r in vh], st.predict([r["input"] for r in vh]))
            S16.write(d / "test_preds.jsonl", [{"input": r["input"], "gold": r["target"], "pred": p, "kind": r["kind"], "ok": e}
                                               for r, p, e in zip(test, preds, ex)])
            res = {"n": n, "seed": seed, "train_rows": len(base) + n, "test": m, "val_hard": mvh, "info": st.info(),
                   "student_train_s": round(fit_s, 1), "device": "cpu"}
            (d / "result.json").write_text(json.dumps(res, indent=2))
            print(n, seed, m["exact"], mvh["exact"], st.best_epoch, round(fit_s), flush=True)


def cmd_report() -> None:
    check()
    man = _man()
    ns = man["arms"]
    R = {(n, s): json.loads((OUT / "arms" / f"n{n}_s{s}" / "result.json").read_text()) for n in ns for s in SEEDS}
    OK = {(n, s): [x["ok"] for x in S16.rows(OUT / "arms" / f"n{n}_s{s}" / "test_preds.jsonl")] for n in ns for s in SEEDS}
    teacher = json.loads((S16.OUT / "teacher_test.json").read_text())["test"]["exact"]
    per_item = man["teacher_secs_per_item"]
    out: dict[str, Any] = {"teacher_exact": teacher, "test_sha256": S16.sha(S16.TEST), "val_hard_sha256": S16.sha(S18.VH),
                           "pool_sha256": man["pool_sha256"], "config": CFG, "seeds": SEEDS, "arms": {}}
    for i, n in enumerate(ns):
        rec: dict[str, Any] = {"n": n, "train_rows": R[(n, SEEDS[0])]["train_rows"]}
        for k in ("exact", "tool_acc", "arg_exact", "per_slot", "valid_json"):
            v = [R[(n, s)]["test"][k] for s in SEEDS]
            rec[k] = {"mean": round(mean(v), 2), "sd": round(stdev(v), 2) if len(v) > 1 else None, "min": min(v), "max": max(v), "per_seed": v}
        rec["pct_of_teacher"] = round(100 * rec["exact"]["mean"] / teacher, 1)
        rec["val_hard_exact"] = [R[(n, s)]["val_hard"]["exact"] for s in SEEDS]
        rec["best_epoch"] = [R[(n, s)]["info"]["best_epoch"] for s in SEEDS]
        stud = [R[(n, s)]["student_train_s"] for s in SEEDS]
        rec["cost_min"] = {"teacher_gpu": round(n * per_item / 60, 1), "student_cpu_per_seed": round(mean(stud) / 60, 1),
                           "total_one_seed": round((n * per_item + mean(stud)) / 60, 1)}
        if i:
            rec["vs_n0"] = [S16.mcnemar(OK[(0, s)], OK[(n, s)]) for s in SEEDS]
            rec["vs_prev"] = [S16.mcnemar(OK[(ns[i - 1], s)], OK[(n, s)]) for s in SEEDS]
        out["arms"][str(n)] = rec
    out["total_cost_min"] = {"teacher_gpu_pool": round(sum(man["teacher_secs"].values()) / 60, 1),
                             "teacher_gpu_new_in_s19": round(man["teacher_secs"]["s19"] / 60, 1),
                             "student_cpu_all_runs": round(sum(R[k]["student_train_s"] for k in R) / 60, 1)}
    (OUT / "report.json").write_text(json.dumps(out, indent=2))
    plot(out, Path("docs/distill_t2_budget_curve.png"))
    print(json.dumps(out, indent=2))


def plot(rep: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    arms = list(rep["arms"].values())
    pos = [a for a in arms if a["n"] > 0]
    base = arms[0]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [3, 2]})
    x = [a["n"] for a in pos]
    for a in pos:
        ax.scatter([a["n"]] * len(a["exact"]["per_seed"]), a["exact"]["per_seed"], color="#4C78A8", alpha=0.35, s=18)
    ax.errorbar(x, [a["exact"]["mean"] for a in pos], yerr=[a["exact"]["sd"] for a in pos], color="#4C78A8", marker="o",
                capsize=3, label="span student, mean ± sd (3 seeds)")
    ax.axhline(base["exact"]["mean"], color="#888", ls="--", lw=1, label=f"no teacher data (n=0): {base['exact']['mean']:.1f}")
    ax.axhline(rep["teacher_exact"], color="#E45756", ls=":", lw=1.5, label=f"teacher (Qwen3-8B): {rep['teacher_exact']:.2f}")
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in x])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("teacher examples added (log scale)")
    ax.set_ylabel("test exact match (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Task 2: exact match vs teacher data")
    ax.legend(fontsize=8, loc="lower right")
    labels = [str(a["n"]) for a in arms]
    tg = [a["cost_min"]["teacher_gpu"] for a in arms]
    sc = [a["cost_min"]["student_cpu_per_seed"] for a in arms]
    bx.bar(labels, tg, color="#F58518", label="teacher GPU (pro-rated)")
    bx.bar(labels, sc, bottom=tg, color="#72B7B2", label="student CPU train (one seed)")
    bx.set_xlabel("teacher examples added")
    bx.set_ylabel("minutes")
    bx.set_title("Cost per arm")
    bx.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["pool", "run", "report"])
    a = ap.parse_args()
    {"pool": cmd_pool, "run": cmd_run, "report": cmd_report}[a.cmd]()


if __name__ == "__main__":
    main()
