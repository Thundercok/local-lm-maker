"""Stage 23: confirm the stage-22 student on a brand-new frozen test (test_v3) that nobody has scored; fix RECIPE.

  python -m tool_lm.distill.stage23 freeze    # build test_v3 (400, split "v3"), check disjointness in code, freeze with sha256
  python -m tool_lm.distill.stage23 students  # every pre-registered student arm on test_v3, once (CPU); refuses to re-score
  python -m tool_lm.distill.stage23 teacher   # Qwen3-8B-4bit (MLX) labels test_v3 once, batch 4, saved every batch
  python -m tool_lm.distill.stage23 report    # report.json + RESULTS.md (McNemar, paired bootstrap CI)

The arms, the primary test and the decision rule are fixed in runs/distill_s23_confirm/prereg.json, written before
test_v3 existed. No training, no new teacher labels for training; checkpoints come from stages 19 and 22.
Synthetic data only; no hand labels. One GPU job at a time: students score on CPU, the teacher runs alone.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from statistics import mean, stdev
from typing import Any

OUT = Path("runs/distill_s23_confirm")
TV3 = OUT / "test_v3.frozen.jsonl"
MAN = OUT / "test_v3_manifest.json"
PREREG = OUT / "prereg.json"
PREDS = OUT / "preds"
TD = OUT / "teacher"
SPLITS_OTHER = ("train", "val", "test", "vhard", "v2")
V3_PREFIXES = ("hi,", "um", "computer,")
BATCH = 4
BOOT_N, BOOT_SEED = 10000, 23


def rows(p: Path) -> list[dict]:
    return [json.loads(l) for l in Path(p).open() if l.strip()]


def log(*a: Any) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- what test_v3 must stay disjoint from
def teacher_inputs() -> set[str]:
    """Every teacher-made input (stage 16, 19, 21 pools and candidates), lowercased."""
    from tool_lm.distill import stage16 as S16

    files = [Path("runs/distill_s21_overnight/pool.jsonl")]
    for td in (S16.OUT / "teacher", Path("runs/distill_s19_t2budget/teacher"), *sorted(Path("runs/distill_s21_overnight/teacher").glob("r[0-9][0-9]"))):
        files += [td / f for f in ("para.jsonl", "new_candidates.jsonl", "new_kept.jsonl", "rewrites.jsonl")]
    return {r["input"].strip().lower() for f in files if f.exists() for r in rows(f)}


def other_rows() -> dict[str, list[dict]]:
    from tool_lm.distill import stage16 as S16
    from tool_lm.distill import stage18 as S18
    from tool_lm.distill import stage21 as S21

    return {"train": rows(S16.DATA / "train.jsonl"), "val": rows(S16.DATA / "val.jsonl"), "test": rows(S16.TEST),
            "val_hard": rows(S18.VH), "test_v2": rows(S21.TV2), "boundary": rows(S16.DATA / "boundary.jsonl")}


def lead(text: str) -> str:
    """First word after the polite prefixes of every split (t2_spec.first_word plus the v3 prefixes)."""
    from tool_lm.distill import t2_spec as S

    t = text.lower()
    for p in V3_PREFIXES:
        if t.startswith(p + " "):
            t = t[len(p) + 1:]
    return S.first_word(t)


def _gold_nums(rs: list[dict], slot: str) -> set:
    out = set()
    for r in rs:
        a = json.loads(r["target"])["args"]
        if slot in a:
            out.add(a[slot])
    return out


def check_disjoint(v3: list[dict], others: dict[str, list[dict]], teacher: set[str]) -> dict[str, Any]:
    """Assert test_v3 shares no input, leading verb, template, string slot value or numeric value with the other splits."""
    from tool_lm.distill import t2_spec as S

    rep: dict[str, Any] = {}
    seen = {r["input"].strip().lower() for rs in others.values() for r in rs} | teacher
    rep["inputs_shared"] = sorted(r["input"] for r in v3 if r["input"].strip().lower() in seen)

    lead_other = {lead(r["input"]) for k, rs in others.items() if k != "boundary" for r in rs}
    rep["leading_words_shared"] = sorted({lead(r["input"]) for r in v3} & lead_other)
    rep["leading_words_shared_with_teacher_pool_info"] = sorted({lead(r["input"]) for r in v3} & {lead(x) for x in teacher})

    tpl_other, tpl_v3 = set(), set()
    for d in (*S.TPL.values(), *S.MISSING.values(), *S.OPT.values(), S.AMBIG, S.OOS):
        for sp, ts in d.items():
            (tpl_v3 if sp == "v3" else tpl_other).update(ts)
    rep["templates_shared"] = sorted(tpl_v3 & tpl_other)

    pools = [S.STEMS, S.FOLDERS, S.QUERIES, S.TITLES, S.LABELS_T, S.TEXTS, S.APPS, S.TIMES, S.PERSONS, S.CITIES, S.EXTS]
    v3_vals = {v.lower() for p in pools for v in p["v3"]}
    other_vals = {v.lower() for p in pools for sp, vs in p.items() if sp != "v3" for v in vs}
    unit = lambda sp: {u for pair in S.UNITS[sp] for u in pair}
    v3_units, other_units = unit("v3"), {u for sp in S.UNITS if sp != "v3" for u in unit(sp)}
    rep["slot_values_shared"] = sorted((v3_vals & other_vals) | (v3_units & other_units))
    # string values (with the v3 units) must not appear as words in any other input, teacher inputs included
    texts = [r["input"].lower() for rs in others.values() for r in rs] + sorted(teacher)
    hits = {}
    for v in sorted(v3_vals | v3_units):
        pat = re.compile(r"(?<![\w.])" + re.escape(v) + r"(?![\w])")
        n = sum(1 for t in texts if pat.search(t))
        if n:
            hits[v] = n
    rep["slot_values_in_other_inputs"] = hits

    num: dict[str, Any] = {}
    for slot in ("minutes", "value", "level"):
        o = set().union(*(_gold_nums(rs, slot) for rs in others.values()))
        mine = _gold_nums(v3, slot)
        num[slot] = sorted(mine & o) if slot != "level" else None
    # levels: every 0..100 value is used by some split; v3 only promises none of the frozen tests' levels
    tests_lv = _gold_nums(others["test"], "level") | _gold_nums(others["test_v2"], "level") | _gold_nums(others["val_hard"], "level")
    num["level_shared_with_frozen_tests"] = sorted(_gold_nums(v3, "level") & tests_lv)
    num["v3_levels_list_ok"] = sorted(S.V3_LEVELS) == sorted(set(range(1, 100)) - set(range(0, 101, 5)) - tests_lv)
    num["level_shared_with_train_info"] = sorted(_gold_nums(v3, "level") & _gold_nums(others["train"], "level"))
    rep["numbers"] = num

    ok = (not rep["inputs_shared"] and not rep["leading_words_shared"] and not rep["templates_shared"] and not rep["slot_values_shared"]
          and not hits and not num["minutes"] and not num["value"] and not num["level_shared_with_frozen_tests"] and num["v3_levels_list_ok"])
    rep["ok"] = ok
    return rep


# ---------------------------------------------------------------- freeze
def cmd_freeze() -> None:
    from tool_lm.distill import stage16 as S16
    from tool_lm.distill import stage18 as S18
    from tool_lm.distill import stage21 as S21
    from tool_lm.distill import t2_spec as S

    if TV3.exists():
        raise SystemExit(f"{TV3} is frozen; refusing to overwrite")
    assert PREREG.exists(), "write prereg.json before building test_v3"
    S21.check_v2()
    others, teacher = other_rows(), teacher_inputs()
    excl = {r["input"].strip().lower() for rs in others.values() for r in rs} | teacher
    v3 = S.generate_test_v3(exclude=excl)
    rep = check_disjoint(v3, others, teacher)
    assert rep["ok"], json.dumps(rep, indent=2)
    S16.write(TV3, v3)
    kinds: dict[str, int] = {}
    for r in v3:
        k = json.loads(r["target"])["tool"]
        kinds[k] = kinds.get(k, 0) + 1
    man = {"n": len(v3), "seed": 23, "split": "v3", "sha256": S16.sha(TV3), "git": S16.git_hash(),
           "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "prereg_sha256": S16.sha(PREREG),
           "prereg_written_at": json.loads(PREREG.read_text())["written_at"], "gold_tools": dict(sorted(kinds.items())),
           "disjoint": rep, "old_test_sha256": S16.sha(S16.TEST), "val_hard_sha256": S16.sha(S18.VH), "test_v2_sha256": S16.sha(S21.TV2),
           "n_teacher_inputs_checked": len(teacher)}
    MAN.write_text(json.dumps(man, indent=2))
    log("froze test_v3", man["sha256"])


def check_v3() -> None:
    from tool_lm.distill import stage16 as S16

    man = json.loads(MAN.read_text())
    assert S16.sha(TV3) == man["sha256"], "test_v3 changed"
    assert S16.sha(PREREG) == man["prereg_sha256"], "prereg.json changed after freezing"


# ---------------------------------------------------------------- students (CPU, once)
def _load_arm(ckpts: list[str]) -> tuple[list, list[float]]:
    from tool_lm.distill import stage20 as E

    models = [E.load(Path(c)) for c in ckpts]
    vh = [json.loads((Path(c).parent / "result.json").read_text())["val_hard"]["exact"] for c in ckpts]
    return models, vh


def _save(p: Path, test: list[dict], preds: list[str]) -> None:
    from tool_lm.distill import stage16 as S16

    _, ok = S16.score([r["target"] for r in test], preds)
    S16.write(p, [{"input": r["input"], "gold": r["target"], "pred": x, "kind": r["kind"], "ok": e} for r, x, e in zip(test, preds, ok)])


def cmd_students() -> None:
    import torch

    from tool_lm.distill import stage20 as E

    torch.set_num_threads(4)
    check_v3()
    pre = json.loads(PREREG.read_text())
    test = rows(TV3)
    texts = [r["input"] for r in test]
    PREDS.mkdir(parents=True, exist_ok=True)
    for name, arm in pre["arms"].items():
        if name == "teacher":
            continue
        meth = arm["method"]
        outs = [PREDS / f"{name}_s{s}.jsonl" for s in (42, 1, 2)] if meth == "single" else [PREDS / f"{name}.jsonl"]
        if any(o.exists() for o in outs):
            raise SystemExit(f"{name} already scored on test_v3; refusing to score twice")
        check_v3()
        models, vh = _load_arm(arm["ckpts"])
        t0 = time.time()
        if meth == "single":
            for o, m in zip(outs, models):
                _save(o, test, m.predict(texts))
        else:
            _save(outs[0], test, E.Ensemble(models, vh).predict(texts, meth))
        log("scored", name, f"{time.time() - t0:.1f}s")


# ---------------------------------------------------------------- teacher (MLX, alone, once)
def cmd_teacher() -> None:
    from tool_lm.distill import t2_teacher as T

    check_v3()
    T.TD = TD
    TD.mkdir(parents=True, exist_ok=True)
    outp, prog = TD / "test_v3_labels.jsonl", TD / "test_v3_progress.jsonl"
    done = {s for b in (rows(prog) if prog.exists() else []) for s in b["keys"]}
    todo = [r for r in rows(TV3) if r["input"] not in done]
    if not todo:
        log("teacher: test_v3 already labelled")
        return
    assert all(len(r["input"]) <= T.MAX_CHARS for r in todo)
    t = T.Teacher(42)
    lab = T.Labeler(t, fewshot_seed=42)
    for i in range(0, len(todo), BATCH):
        ch, t0 = todo[i:i + BATCH], time.time()
        res = [x or (None, "") for x in T.run_safe(lab.label, [r["input"] for r in ch], "test_v3")]
        secs = time.time() - t0
        T.append(outp, [{"input": r["input"], "gold": r["target"], "kind": r["kind"], "teacher": l, "raw": raw} for r, (l, raw) in zip(ch, res)])
        T.log_batch(prog, [r["input"] for r in ch], secs)
        T.add_cost("test_v3_label", secs)
        if (i // BATCH) % 10 == 0:
            log(f"test_v3 label {i + len(ch)}/{len(todo)}")


# ---------------------------------------------------------------- report
def paired_bootstrap(a: list[bool], b: list[bool], n: int = BOOT_N, seed: int = BOOT_SEED) -> dict[str, float]:
    """95% percentile CI of exact(b) - exact(a) in points, resampling items with replacement."""
    r = random.Random(seed)
    k = len(a)
    d = [int(y) - int(x) for x, y in zip(a, b)]
    stats = sorted(100 * sum(d[r.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return {"diff": round(100 * sum(d) / k, 2), "lo": round(stats[int(0.025 * n)], 2), "hi": round(stats[int(0.975 * n) - 1], 2),
            "resamples": n, "seed": seed}


def cmd_report() -> None:
    from tool_lm.distill import stage16 as S16

    check_v3()
    pre, man = json.loads(PREREG.read_text()), json.loads(MAN.read_text())
    tl = rows(TD / "test_v3_labels.jsonl")
    assert len(tl) == man["n"], "teacher has not labelled all of test_v3"
    order = {r["input"]: i for i, r in enumerate(rows(TV3))}
    tl.sort(key=lambda r: order[r["input"]])
    teacher_m, teacher_ok = S16.score([r["gold"] for r in tl], [r["teacher"] or "" for r in tl])
    cost = json.loads((TD / "cost.json").read_text())

    def load(name: str) -> tuple[dict, list[bool]]:
        p = rows(PREDS / f"{name}.jsonl")
        return S16.score([r["gold"] for r in p], [r["pred"] for r in p])

    arms: dict[str, Any] = {}
    oks: dict[str, list[bool]] = {}
    for name in ("primary", "cmp_unmasked_2670_avg_prob", "secondary_masked_7104_avg_prob", "recipe_masked_2670_vote"):
        m, ok = load(name)
        arms[name], oks[name] = m, ok
    singles = {s: load(f"cmp_masked_2670_single_s{s}") for s in (42, 1, 2)}
    for s, (m, ok) in singles.items():
        arms[f"cmp_masked_2670_single_s{s}"], oks[f"cmp_masked_2670_single_s{s}"] = m, ok
    ex = [singles[s][0]["exact"] for s in (42, 1, 2)]
    single_mean = {"exact_mean": round(mean(ex), 2), "exact_sd_sample": round(stdev(ex), 2), "per_seed": ex}
    for k in arms:
        arms[k]["pct_of_teacher"] = round(100 * arms[k]["exact"] / teacher_m["exact"], 1)
    prim = oks["primary"]
    mc = {k: S16.mcnemar(oks[k], prim) for k in oks if k != "primary"}  # primary vs k: fixed = primary right, k wrong
    mc["teacher"] = S16.mcnemar(teacher_ok, prim)
    ci = paired_bootstrap(oks["cmp_unmasked_2670_avg_prob"], prim)
    p = mc["cmp_unmasked_2670_avg_prob"]
    holds = S16.exact_mcnemar_p(p["fixed"], p["broken"]) < pre["primary_test"]["alpha"] and arms["primary"]["exact"] > arms["cmp_unmasked_2670_avg_prob"]["exact"]
    recipe_avg = arms["recipe_masked_2670_vote"]["exact"] <= arms["primary"]["exact"]
    rep = {"stage": 23, "git": S16.git_hash(), "prereg_sha256": man["prereg_sha256"], "prereg_written_at": pre["written_at"],
           "test_v3_sha256": man["sha256"], "test_v3_frozen_at": man["frozen_at"], "seeds": [42, 1, 2],
           "config": {"arms": pre["arms"], "ab_scale": 1.0, "bootstrap": {"resamples": BOOT_N, "seed": BOOT_SEED}},
           "checkpoint_sha256": {c: S16.sha(Path(c)) for a in pre["arms"].values() for c in a.get("ckpts", [])},
           "teacher": {**teacher_m, "gpu_min": round(cost.get("test_v3_label", 0) / 60, 1)}, "arms": arms,
           "masked_2670_single_mean": {**single_mean, "pct_of_teacher": round(100 * single_mean["exact_mean"] / teacher_m["exact"], 1)},
           "mcnemar_primary_vs": mc, "primary_diff_ci95": ci,
           "verdict": {"primary_claim_holds": holds, "recipe_switch_to_avg_prob": recipe_avg}}
    (OUT / "report.json").write_text(json.dumps(rep, indent=2))
    write_results(rep)
    log("report written", json.dumps(rep["verdict"]))


NAMES = {"primary": "**primary**: masked n=2670, 3-seed `avg_prob`", "cmp_unmasked_2670_avg_prob": "unmasked n=2670, 3-seed `avg_prob`",
         "secondary_masked_7104_avg_prob": "masked n=7104, 3-seed `avg_prob`", "recipe_masked_2670_vote": "masked n=2670, 3-seed `vote`",
         "cmp_masked_2670_single_s42": "masked n=2670, seed 42 alone", "cmp_masked_2670_single_s1": "masked n=2670, seed 1 alone",
         "cmp_masked_2670_single_s2": "masked n=2670, seed 2 alone"}


def _mc(x: dict) -> str:
    return f"{x['fixed']}/{x['broken']}, p = {x['p']:.2g}"


def write_results(rep: dict[str, Any]) -> None:
    t, ci, v = rep["teacher"], rep["primary_diff_ci95"], rep["verdict"]
    L = ["# Stage 23: confirmation on a fresh frozen test_v3 (synthetic only)", "",
         "Auto-written by `python -m tool_lm.distill.stage23 report`. Raw greedy numbers; no tuning on test_v3.", "",
         "## Setup",
         f"- Pre-registration `prereg.json` written {rep['prereg_written_at']} (sha256 `{rep['prereg_sha256'][:16]}…`), before test_v3 existed.",
         f"- test_v3: 400 items, split \"v3\" (new verbs, templates, fillers, slot values), frozen {rep['test_v3_frozen_at']}, "
         f"sha256 `{rep['test_v3_sha256']}`. Disjointness from train, val, old test, val_hard, test_v2 and all teacher inputs is asserted in code "
         "(`test_v3_manifest.json`).",
         "- Arms reuse stage 19 (unmasked) and stage 22 (masked) checkpoints; no training, no new teacher labels for training. Each arm scored once.",
         f"- Teacher (Qwen3-8B-4bit, same few-shot labeler) on test_v3: exact {t['exact']}, {t['gpu_min']} GPU min.", "",
         "## Results (test_v3, 400 items)", "",
         "| Arm | Exact | Tool acc | Arg exact | Valid JSON | % of teacher | Primary vs this arm (fixed/broken, p) |", "|---|---|---|---|---|---|---|",
         f"| teacher | {t['exact']} | {t['tool_acc']} | {t['arg_exact']} | {t['valid_json']} | 100.0 | {_mc(rep['mcnemar_primary_vs']['teacher'])} |"]
    for k, m in rep["arms"].items():
        L.append(f"| {NAMES[k]} | {m['exact']} | {m['tool_acc']} | {m['arg_exact']} | {m['valid_json']} | {m['pct_of_teacher']} | "
                 f"{'—' if k == 'primary' else _mc(rep['mcnemar_primary_vs'][k])} |")
    sm = rep["masked_2670_single_mean"]
    L += ["", f"- Masked n=2670 single-seed mean: {sm['exact_mean']} ± {sm['exact_sd_sample']} (sample sd; per seed {sm['per_seed']}), "
          f"{sm['pct_of_teacher']}% of teacher.",
          "- fixed = items the primary gets right and the other arm gets wrong; broken = the reverse. Exact two-sided McNemar.",
          f"- Primary − unmasked n=2670 `avg_prob`: {ci['diff']:+.2f} points, 95% paired bootstrap CI [{ci['lo']:+.2f}, {ci['hi']:+.2f}] "
          f"({ci['resamples']} resamples, seed {ci['seed']}).", "",
          "## Pre-registered verdicts",
          f"- Primary claim (masked beats unmasked at n=2670 with `avg_prob`, p < 0.05): **{'holds' if v['primary_claim_holds'] else 'does not hold'}**.",
          f"- RECIPE ensemble rule → `avg_prob` if `vote` is not better on test_v3: **{'switch to avg_prob' if v['recipe_switch_to_avg_prob'] else 'keep vote'}**.",
          "- No correction for multiple comparisons; only the primary test was pre-registered as confirmatory.", "",
          "## Files", "`prereg.json`, `test_v3.frozen.jsonl`, `test_v3_manifest.json`, `preds/`, `teacher/`, `report.json`.", ""]
    (OUT / "RESULTS.md").write_text("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["freeze", "students", "teacher", "report"])
    a = ap.parse_args()
    {"freeze": cmd_freeze, "students": cmd_students, "teacher": cmd_teacher, "report": cmd_report}[a.cmd]()


if __name__ == "__main__":
    main()
