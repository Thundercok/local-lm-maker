"""Stage 21 (overnight, unattended): extend the task-2 teacher pool past 2,670, train bigger arms, 3-seed vote ensembles,
and score everything on a fresh frozen test (test_v2) as well as the old test.

  python -m tool_lm.distill.stage21 all          # every step below in order; each step resumes from its saved outputs
  python -m tool_lm.distill.stage21 freeze       # 1. test_v2 (400, split "v2"), sha256 frozen before any training
  python -m tool_lm.distill.stage21 teacher      # 2. pool rounds (para 110 sources + new 4 prompts/kind), batch 4, ~4.5 h budget
  python -m tool_lm.distill.stage21 teacher_v2   #    the teacher labels test_v2 once (same few-shot labeler as stage 16)
  python -m tool_lm.distill.stage21 pool         #    stage 19 pool order (2,670) + new items shuffled with seed 21, appended
  python -m tool_lm.distill.stage21 train        # 3. arms n in {5340, max} x 3 seeds on CPU (n = 2670: stage 19 checkpoints)
  python -m tool_lm.distill.stage21 score        # 4. singles + 3-seed vote ensembles on the old test and on test_v2, once each
  python -m tool_lm.distill.stage21 report       # 5. report.json, RESULTS.md, docs/distill_t2_budget_curve_ext.png

Rules fixed before training: SpanBiLSTM config, seeds, epochs, patience, val_hard checkpoint rule from stage 18; ensemble =
stage 20 majority vote. GPU: MLX teacher jobs run as subprocesses one at a time; students train on CPU afterwards.
Synthetic data only; no hand labels.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean, stdev
from typing import Any

OUT = Path("runs/distill_s21_overnight")
TV2 = OUT / "test_v2.frozen.jsonl"
TD = OUT / "teacher"
STEPS = OUT / "steps"
BUDGET_S = 4.5 * 3600
TARGET_POOL = 8000
PARA_SOURCES_PER_ROUND, NEW_PROMPTS_PER_KIND = 110, 4
PARA_OFFSET0, NEW_OFFSET0 = 440, 14  # stage 16 + 19 used train sources [0, 440) and prompt indices [0, 14)
N_TRAIN = 2400
BATCH = 4
POOL_SEED = 21
MAX_ATTEMPTS = 3


def log(*a: Any) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def done(step: str) -> bool:
    return (STEPS / f"{step}.done").exists()


def mark(step: str, info: dict | None = None) -> None:
    STEPS.mkdir(parents=True, exist_ok=True)
    (STEPS / f"{step}.done").write_text(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), **(info or {})}))


def rows(p: Path) -> list[dict]:
    return [json.loads(l) for l in Path(p).open() if l.strip()]


# ---------------------------------------------------------------- 1. freeze test_v2
def cmd_freeze() -> None:
    from tool_lm.distill import stage16 as S16
    from tool_lm.distill import stage18 as S18
    from tool_lm.distill import t2_spec as S

    if TV2.exists():
        log("test_v2 already frozen")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    d = S.generate()
    excl = {r["input"].lower() for s in d.values() for r in s} | {r["input"].lower() for r in S.boundary_items()}
    excl |= {r["input"].lower() for r in rows(S18.VH)}
    for td in (S16.OUT / "teacher", Path("runs/distill_s19_t2budget/teacher")):
        for f in ("para.jsonl", "new_candidates.jsonl", "rewrites.jsonl"):
            if (td / f).exists():
                excl |= {r["input"].lower() for r in rows(td / f)}
    v2 = S.generate_test_v2(exclude=excl)
    S16.write(TV2, v2)
    fw = lambda rs: {S.first_word(r["input"]) for r in rs}
    man = {"n": len(v2), "seed": 21, "sha256": S16.sha(TV2), "git": S16.git_hash(), "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "first_words_shared": {"test": sorted(fw(v2) & fw(d["test"])), "train": sorted(fw(v2) & fw(d["train"])),
                                  "val_hard": sorted(fw(v2) & fw(rows(S18.VH)))},
           "levels_note": "volume levels: non-multiples of 5 unused by the old test (all 0..100 values are taken by some split)",
           "old_test_sha256": S16.sha(S16.TEST), "val_hard_sha256": S16.sha(S18.VH)}
    (OUT / "test_v2_manifest.json").write_text(json.dumps(man, indent=2))
    log("froze test_v2", man["sha256"])


def check_v2() -> None:
    from tool_lm.distill import stage16 as S16
    from tool_lm.distill import stage18 as S18

    S18.check()
    assert S16.sha(TV2) == json.loads((OUT / "test_v2_manifest.json").read_text())["sha256"], "test_v2 changed"


# ---------------------------------------------------------------- 2. teacher pool rounds
def _state() -> dict[str, Any]:
    p = TD / "state.json"
    return json.loads(p.read_text()) if p.exists() else {"wall_s": 0.0, "jobs": {}}


def _save_state(st: dict[str, Any]) -> None:
    TD.mkdir(parents=True, exist_ok=True)
    (TD / "state.json").write_text(json.dumps(st, indent=2))


def _round_dirs() -> list[Path]:
    return sorted(p for p in TD.glob("r[0-9][0-9]") if p.is_dir())


def round_items(rd: Path) -> list[dict]:
    out = rows(rd / "para.jsonl") if (rd / "para.jsonl").exists() else []
    return out + (rows(rd / "new_kept.jsonl") if (rd / "new_kept.jsonl").exists() else [])


def _run_job(st: dict[str, Any], key: str, args: list[str]) -> bool:
    """Run one teacher subprocess (resumable); relaunch up to MAX_ATTEMPTS times on failure. Wall time goes to state."""
    if st["jobs"].get(key, {}).get("ok"):
        return True
    for attempt in range(1, MAX_ATTEMPTS + 1):
        log("teacher job", key, "attempt", attempt)
        t0 = time.time()
        rc = subprocess.call([sys.executable, "-m", "tool_lm.distill.t2_teacher", *args])
        st["wall_s"] = round(st["wall_s"] + time.time() - t0, 1)
        st["jobs"][key] = {"ok": rc == 0, "attempts": attempt, "rc": rc}
        _save_state(st)
        if rc == 0:
            return True
        time.sleep(30)
    log("teacher job", key, "gave up after", MAX_ATTEMPTS, "attempts")
    return False


def cmd_teacher() -> None:
    if done("teacher"):
        return
    from tool_lm.distill import stage18 as S18

    st = _state()
    n_have = 2670 + sum(len(round_items(rd)) for rd in _round_dirs())
    k = 0
    while True:
        rd = TD / f"r{k:02d}"
        finished = (rd / "round.done").exists()
        if not finished:
            walls = [json.loads((r / "round.done").read_text())["wall_s"] for r in _round_dirs() if (r / "round.done").exists()]
            est = mean(walls) if walls else 0.0
            off = PARA_OFFSET0 + k * PARA_SOURCES_PER_ROUND
            reason = ("budget" if st["wall_s"] + est > BUDGET_S else "pool_target" if n_have >= TARGET_POOL
                      else "sources" if off + PARA_SOURCES_PER_ROUND > N_TRAIN else None)
            if reason and not rd.exists():
                log("teacher stops before round", k, "reason", reason, "wall_s", st["wall_s"], "pool", n_have)
                break
            rd.mkdir(parents=True, exist_ok=True)
            w0 = st["wall_s"]
            prior = ["--prior-dir", "runs/distill_s16_task2/teacher", "--prior-dir", "runs/distill_s19_t2budget/teacher"]
            for r in _round_dirs():
                prior += ["--prior-dir", str(r)]
            common = ["--out-dir", str(rd), *prior, "--extra-held", str(S18.VH), "--extra-held", str(TV2), "--batch", str(BATCH),
                      "--seed", str(2100 + k)]
            _run_job(st, f"r{k:02d}_para", ["para", *common, "--shuffle-seed", "42", "--offset", str(off), "--n-sources", str(PARA_SOURCES_PER_ROUND)])
            _run_job(st, f"r{k:02d}_new", ["new", *common, "--offset", str(NEW_OFFSET0 + k * NEW_PROMPTS_PER_KIND), "--per-kind", str(NEW_PROMPTS_PER_KIND)])
            items = len(round_items(rd))
            (rd / "round.done").write_text(json.dumps({"wall_s": round(st["wall_s"] - w0, 1), "items": items}))
            log("round", k, "done: +", items, "items; teacher wall", round(st["wall_s"] / 60, 1), "min")
        n_have = 2670 + sum(len(round_items(r)) for r in _round_dirs())
        k += 1
    mark("teacher", {"wall_s": st["wall_s"], "pool": n_have, "rounds": len(_round_dirs())})


def _teacher_gen_secs() -> float:
    tot = 0.0
    for rd in _round_dirs():
        c = rd / "cost.json"
        if c.exists():
            tot += sum(v for k, v in json.loads(c.read_text()).items() if k in ("para", "new_gen", "new_label"))
    return tot


def cmd_teacher_v2() -> None:
    """Teacher labels test_v2 once (MLX; run as its own process)."""
    from tool_lm.distill import t2_teacher as T

    check_v2()
    T.TD = TD
    TD.mkdir(parents=True, exist_ok=True)
    outp, prog = TD / "test_v2_labels.jsonl", TD / "test_v2_progress.jsonl"
    done_keys = {s for b in (rows(prog) if prog.exists() else []) for s in b["keys"]}
    todo = [r for r in rows(TV2) if r["input"] not in done_keys]
    if todo:
        t = T.Teacher(42)
        lab = T.Labeler(t, fewshot_seed=42)
        for i in range(0, len(todo), BATCH):
            ch, t0 = todo[i:i + BATCH], time.time()
            res = [x or (None, "") for x in T.run_safe(lab.label, [r["input"] for r in ch], "test_v2")]
            secs = time.time() - t0
            T.append(outp, [{"input": r["input"], "gold": r["target"], "kind": r["kind"], "teacher": l, "raw": raw} for r, (l, raw) in zip(ch, res)])
            T.log_batch(prog, [r["input"] for r in ch], secs)
            T.add_cost("test_v2_label", secs)
            log(f"test_v2 label {i + len(ch)}/{len(todo)}")


def _teacher_v2_step() -> None:
    if done("teacher_v2"):
        return
    for attempt in range(1, MAX_ATTEMPTS + 1):
        rc = subprocess.call([sys.executable, "-m", "tool_lm.distill.stage21", "teacher_v2"])
        if rc == 0 and len(rows(TD / "test_v2_labels.jsonl")) >= 400:
            mark("teacher_v2")
            return
        log("teacher_v2 failed, attempt", attempt)
        time.sleep(30)
    raise SystemExit("teacher_v2 failed")


# ---------------------------------------------------------------- pool
def extended_pool(old: list[dict], new: list[dict], seed: int = POOL_SEED) -> list[dict]:
    """Stage 19 order kept as the prefix; new items shuffled and appended (so n <= len(old) arms equal stage 19's)."""
    new = [{**r, "pool": "s21"} for r in new]
    random.Random(seed).shuffle(new)
    return list(old) + new


def arm_sizes(pool_len: int, base: int = 2670) -> list[int]:
    out = [base]
    for n in (2 * base, pool_len):
        if base < n <= pool_len and n not in out:
            out.append(n)
    return out


def cmd_pool() -> None:
    from tool_lm.distill import stage16 as S16

    if (OUT / "pool.jsonl").exists():
        return
    old = rows(Path("runs/distill_s19_t2budget/pool.jsonl"))
    new = [x for rd in _round_dirs() for x in round_items(rd)]
    pool = extended_pool(old, new)
    S16.write(OUT / "pool.jsonl", pool)
    gen_s = _teacher_gen_secs()
    s19 = json.loads(Path("runs/distill_s19_t2budget/manifest.json").read_text())
    man = {"n_pool": len(pool), "n_s19_prefix": len(old), "n_s21": len(new), "shuffle_seed": POOL_SEED, "arms": arm_sizes(len(pool)),
           "teacher_secs_s16_s19": sum(s19["teacher_secs"].values()), "teacher_secs_s21": round(gen_s, 1),
           "teacher_secs_per_item_s21": round(gen_s / max(1, len(new)), 3), "teacher_state": _state(),
           "pool_sha256": S16.sha(OUT / "pool.jsonl"), "test_v2_sha256": S16.sha(TV2), "test_sha256": S16.sha(S16.TEST),
           "git": S16.git_hash(), "made_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "rounds": {rd.name: json.loads((rd / "round.done").read_text()) for rd in _round_dirs() if (rd / "round.done").exists()}}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=2))
    log("pool", len(pool), "arms", man["arms"])


def _man() -> dict[str, Any]:
    return json.loads((OUT / "manifest.json").read_text())


# ---------------------------------------------------------------- 3. train
def ckpt_dir(n: int, seed: int) -> Path:
    return (Path("runs/distill_s19_t2budget/arms") if n <= 2670 else OUT / "arms") / f"n{n}_s{seed}"


def cmd_train() -> None:
    from tool_lm.distill import stage16 as S16
    from tool_lm.distill import stage18 as S18
    from tool_lm.distill import t2_span as P

    check_v2()
    assert S16.sha(OUT / "pool.jsonl") == _man()["pool_sha256"], "pool changed"
    base, pool, vh = rows(S16.DATA / "train.jsonl"), rows(OUT / "pool.jsonl"), rows(S18.VH)
    for n in _man()["arms"]:
        if n <= 2670:
            continue
        for seed in S18.SEEDS:
            d = ckpt_dir(n, seed)
            if (d / "result.json").exists():
                continue
            t0 = time.time()
            st = P.SpanBiLSTM(seed=seed, **S18.CFG).fit(base + pool[:n], vh, d)
            fit_s = time.time() - t0
            mvh, _ = S16.score([r["target"] for r in vh], st.predict([r["input"] for r in vh]))
            res = {"n": n, "seed": seed, "train_rows": len(base) + n, "val_hard": mvh, "info": st.info(), "student_train_s": round(fit_s, 1), "device": "cpu"}
            (d / "result.json").write_text(json.dumps(res, indent=2))
            log("trained", n, seed, "val_hard", mvh["exact"], "epoch", st.best_epoch, "s", round(fit_s))
    mark("train")


# ---------------------------------------------------------------- 4. score (each predictor on each test once)
def all_arms() -> list[int]:
    s19 = json.loads(Path("runs/distill_s19_t2budget/manifest.json").read_text())["arms"]
    return sorted(set(s19) | set(_man()["arms"]))


def _write_preds(p: Path, test: list[dict], preds: list[str]) -> list[bool]:
    from tool_lm.distill import stage16 as S16

    m, ex = S16.score([r["target"] for r in test], preds)
    S16.write(p, [{"input": r["input"], "gold": r["target"], "pred": x, "kind": r["kind"], "ok": e} for r, x, e in zip(test, preds, ex)])
    return ex


def cmd_score() -> None:
    from tool_lm.distill import stage16 as S16
    from tool_lm.distill import stage18 as S18
    from tool_lm.distill import stage20 as E

    tests = {"test": rows(S16.TEST), "test_v2": rows(TV2)}
    for n in all_arms():
        models = [E.load(ckpt_dir(n, s) / "best.pt") for s in S18.SEEDS]
        vhx = [json.loads((ckpt_dir(n, s) / "result.json").read_text())["val_hard"]["exact"] for s in S18.SEEDS]
        ens = E.Ensemble(models, vhx)
        for tname, test in tests.items():
            texts = [r["input"] for r in test]
            for s, m in zip(S18.SEEDS, models):
                old = ckpt_dir(n, s) / "test_preds.jsonl"
                p = OUT / "preds" / tname / f"n{n}_s{s}.jsonl"
                if p.exists() or (tname == "test" and n <= 2670 and old.exists()):
                    continue  # scored once already (stage 19 for the old test)
                check_v2()
                _write_preds(p, test, m.predict(texts))
            pe = OUT / "preds" / tname / f"n{n}_ens.jsonl"
            if pe.exists() or (tname == "test" and (E.OUT / "arms" / f"n{n}" / "test_preds.jsonl").exists()):
                continue  # stage 20 already scored the old-test ensembles for n <= 2670
            check_v2()
            _write_preds(pe, test, ens.predict(texts, "vote"))
        log("scored arm", n)
    mark("score")


def _ok(tname: str, n: int, who: str) -> list[bool]:
    from tool_lm.distill import stage20 as E

    p = OUT / "preds" / tname / f"n{n}_{who}.jsonl"
    if not p.exists() and tname == "test":
        p = (E.OUT / "arms" / f"n{n}" / "test_preds.jsonl") if who == "ens" else (ckpt_dir(n, int(who[1:])) / "test_preds.jsonl")
    return [x["ok"] for x in rows(p)]


# ---------------------------------------------------------------- 5. report
def cmd_report() -> None:
    from tool_lm.distill import stage16 as S16
    from tool_lm.distill import stage18 as S18

    check_v2()
    man, seeds = _man(), S18.SEEDS
    tv = rows(TD / "test_v2_labels.jsonl")
    t_v2 = S16.score([r["gold"] for r in tv], [r["teacher"] or "" for r in tv])[0]
    teacher = {"test": json.loads((S16.OUT / "teacher_test.json").read_text())["test"], "test_v2": t_v2}
    s19 = json.loads(Path("runs/distill_s19_t2budget/report.json").read_text())["arms"]
    per_item = man["teacher_secs_per_item_s21"]
    arms = all_arms()
    rep: dict[str, Any] = {"teacher": teacher, "seeds": seeds, "git": S16.git_hash(), "pool": man["n_pool"], "arms_new": man["arms"],
                           "test_sha256": S16.sha(S16.TEST), "test_v2_sha256": S16.sha(TV2), "val_hard_sha256": S16.sha(S18.VH),
                           "teacher_wall_min_s21": round(man["teacher_state"]["wall_s"] / 60, 1),
                           "teacher_gen_min_s21": round(man["teacher_secs_s21"] / 60, 1), "arms": {}}
    for i, n in enumerate(arms):
        rec: dict[str, Any] = {"n": n}
        if n <= 2670:
            tg, sc = s19[str(n)]["cost_min"]["teacher_gpu"], s19[str(n)]["cost_min"]["student_cpu_per_seed"]
        else:
            tg = round((man["teacher_secs_s16_s19"] + (n - 2670) * per_item) / 60, 1)
            sc = round(mean(json.loads((ckpt_dir(n, s) / "result.json").read_text())["student_train_s"] for s in seeds) / 60, 1)
        rec["cost_min"] = {"teacher_gpu": tg, "student_cpu_per_seed": sc, "student_cpu_3_seeds": round(3 * sc, 1)}
        for tname in ("test", "test_v2"):
            oks = {s: _ok(tname, n, f"s{s}") for s in seeds}
            ens = _ok(tname, n, "ens")
            ex = [round(100 * sum(o) / len(o), 2) for o in oks.values()]
            r: dict[str, Any] = {"single": {"mean": round(mean(ex), 2), "sd": round(stdev(ex), 2) if len(ex) > 1 else None, "per_seed": ex},
                                 "ensemble": round(100 * sum(ens) / len(ens), 2)}
            r["pct_of_teacher"] = {"single_mean": round(100 * r["single"]["mean"] / teacher[tname]["exact"], 1),
                                   "ensemble": round(100 * r["ensemble"] / teacher[tname]["exact"], 1)}
            if i:
                prev = arms[i - 1]
                r["vs_prev_single"] = [S16.mcnemar(_ok(tname, prev, f"s{s}"), oks[s]) for s in seeds]
                r["vs_prev_ensemble"] = S16.mcnemar(_ok(tname, prev, "ens"), ens)
            rec[tname] = r
        rep["arms"][str(n)] = rec
    (OUT / "report.json").write_text(json.dumps(rep, indent=2))
    plot(rep, Path("docs/distill_t2_budget_curve_ext.png"))
    write_results(rep, man)
    mark("report")
    log("report written")


def plot(rep: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    arms = [a for a in rep["arms"].values() if a["n"] > 0]
    x = [a["n"] for a in arms]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [3, 2]})
    for tname, col in (("test", "#4C78A8"), ("test_v2", "#54A24B")):
        lab = "old test" if tname == "test" else "test_v2 (fresh)"
        ax.errorbar(x, [a[tname]["single"]["mean"] for a in arms], yerr=[a[tname]["single"]["sd"] for a in arms], color=col, marker="o",
                    capsize=3, label=f"{lab}: single, mean ± sd")
        ax.plot(x, [a[tname]["ensemble"] for a in arms], color=col, marker="s", ls="--", label=f"{lab}: 3-seed vote")
        ax.axhline(rep["teacher"][tname]["exact"], color=col, ls=":", lw=1.3, label=f"teacher on {lab}: {rep['teacher'][tname]['exact']:.2f}")
    b = rep["arms"]["0"]
    ax.axhline(b["test"]["single"]["mean"], color="#888", ls="-.", lw=0.8, label=f"n=0, old test: {b['test']['single']['mean']:.1f}")
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in x], fontsize=8)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("teacher examples added (log scale)")
    ax.set_ylabel("exact match (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Task 2: exact match vs teacher data (extended)")
    ax.legend(fontsize=7, loc="lower right")
    all_a = list(rep["arms"].values())
    labels = [str(a["n"]) for a in all_a]
    tg = [a["cost_min"]["teacher_gpu"] for a in all_a]
    sc = [a["cost_min"]["student_cpu_3_seeds"] for a in all_a]
    bx.bar(labels, tg, color="#F58518", label="teacher GPU")
    bx.bar(labels, sc, bottom=tg, color="#72B7B2", label="student CPU (3 seeds)")
    bx.set_xlabel("teacher examples added")
    bx.set_ylabel("minutes")
    bx.set_title("Cost per arm")
    bx.tick_params(axis="x", labelsize=7)
    bx.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _mc(x: dict) -> str:
    return f"{x['fixed']}/{x['broken']} p={x['p']:.2g}"


def write_results(rep: dict[str, Any], man: dict[str, Any]) -> None:
    L = ["# Stage 21: task-2 pool past 2,670, bigger arms, 3-seed vote, fresh test_v2 (synthetic only)", "",
         "Auto-written by `python -m tool_lm.distill.stage21 report` (numbers only; no interpretation).", "",
         "## Setup",
         f"- test_v2: 400 items, split \"v2\" (new templates, verbs, slot values), sha256 `{rep['test_v2_sha256']}`, frozen before training.",
         f"- Pool: stage 19 order (2,670) + {man['n_s21']} new teacher items (shuffle seed 21) = {man['n_pool']}. Rounds: {len(man['rounds'])}.",
         f"- Teacher wall time in stage 21: {rep['teacher_wall_min_s21']} min (generation seconds {rep['teacher_gen_min_s21']} min); "
         f"seconds per new item {man['teacher_secs_per_item_s21']}.",
         "- Arms ≤ 2670 reuse stage 19 checkpoints; new arms train on CPU with the stage 18 config, 3 seeds, val_hard selection.",
         "- Ensemble: stage 20 majority vote. Old-test predictions for n ≤ 2670 come from stages 19/20 (scored once there).",
         f"- Teacher: old test {rep['teacher']['test']['exact']}, test_v2 {rep['teacher']['test_v2']['exact']} (same few-shot labeler).", ""]
    for tname in ("test_v2", "test"):
        L += [f"## {'test_v2 (clean)' if tname == 'test_v2' else 'old test (continuity)'}", "",
              "| n | Single mean ± sd | Ensemble | % teacher (single / ens.) | vs previous n, singles (seeds 42, 1, 2) | vs previous n, ensemble |",
              "|---|---|---|---|---|---|"]
        for a in rep["arms"].values():
            r = a[tname]
            vp = "; ".join(_mc(x) for x in r["vs_prev_single"]) if "vs_prev_single" in r else "—"
            ve = _mc(r["vs_prev_ensemble"]) if "vs_prev_ensemble" in r else "—"
            L.append(f"| {a['n']} | {r['single']['mean']} ± {r['single']['sd']} | {r['ensemble']} | {r['pct_of_teacher']['single_mean']} / "
                     f"{r['pct_of_teacher']['ensemble']} | {vp} | {ve} |")
        L.append("")
    L += ["## Cost (minutes)", "", "| n | Teacher GPU (cumulative) | Student CPU per seed | Student CPU, 3 seeds |", "|---|---|---|---|"]
    L += [f"| {a['n']} | {a['cost_min']['teacher_gpu']} | {a['cost_min']['student_cpu_per_seed']} | {a['cost_min']['student_cpu_3_seeds']} |"
          for a in rep["arms"].values()]
    L += ["", "## Files", "`test_v2.frozen.jsonl` + `test_v2_manifest.json`, `teacher/` (rounds r00.., state.json, oom_skips.jsonl if any, "
          "test_v2_labels.jsonl), `pool.jsonl`, `manifest.json`, `arms/`, `preds/`, `report.json`, `run.log`. "
          "Plot: `docs/distill_t2_budget_curve_ext.png`.", ""]
    (OUT / "RESULTS.md").write_text("\n".join(L))


# ---------------------------------------------------------------- driver
def cmd_all() -> None:
    log("stage 21 driver start")
    cmd_freeze()
    cmd_teacher()
    _teacher_v2_step()
    cmd_pool()
    if not done("train"):
        cmd_train()
    if not done("score"):
        cmd_score()
    cmd_report()
    log("stage 21 finished")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["all", "freeze", "teacher", "teacher_v2", "pool", "train", "score", "report"])
    a = ap.parse_args()
    {"all": cmd_all, "freeze": cmd_freeze, "teacher": cmd_teacher, "teacher_v2": cmd_teacher_v2, "pool": cmd_pool,
     "train": cmd_train, "score": cmd_score, "report": cmd_report}[a.cmd]()


if __name__ == "__main__":
    main()
