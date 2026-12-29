"""Stage 25 (task 2): fix the student's over-abstention on human-written requests (MASSIVE en-US), label-free.

  python -m tool_lm.distill.stage25 prereg    # writes prereg.json (arms, dev choice rule, primary test) BEFORE any split exists
  python -m tool_lm.distill.stage25 build     # massive_dev, massive_test2 (frozen, sha256), unlabeled pool (inputs only)
  python -m tool_lm.distill.stage25 teacher   # MLX: teacher labels the pool (training data) and test2 (scoring); resumable
  python -m tool_lm.distill.stage25 train     # CPU: arm B students (n=2670 + teacher-labelled pool), 3 seeds, masked BIO
  python -m tool_lm.distill.stage25 dev       # every ab_scale / arm choice, on massive_dev only
  python -m tool_lm.distill.stage25 test      # each arm on massive_test2 exactly once (sha checked first)
  python -m tool_lm.distill.stage25 report    # report.json + RESULTS.md (+ test_v3 diagnostic, not a claim)

Gold labels on dev/test2 are stage 24's rule proxies over MASSIVE's own annotations (plus one pre-registered extension
for dates that contain exactly one day word, e.g. "next sunday"). They are never used for training: the pool is inputs
only, labelled by the teacher.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

OUT = Path("runs/distill_s25_realtext")
PREREG = OUT / "prereg.json"
DEV = OUT / "massive_dev.jsonl"
TEST2 = OUT / "massive_test2.frozen.jsonl"
POOL = OUT / "pool_inputs.jsonl"
MAN = OUT / "manifest.json"
TD = OUT / "teacher"
SEED = 25
SCALES = (1.0, 0.75, 0.5, 0.25, 0.1)
IN_SCEN = ("calendar", "audio", "alarm")
POOL_IN, POOL_OOS = 1000, 500
CLASSES = ("create_event", "set_reminder", "missing_calendar", "missing_volume", "out_of_scope")
SCARCE = CLASSES[:4]
CKPT = {"baseline": "runs/distill_s19_t2budget/arms/n0", "primary": "runs/distill_s22_mask_tags/arms/n2670", "B": str(OUT / "arms" / "B")}
SEEDS = (42, 1, 2)
BATCH = 4
BOOT = 10000


def rows(p: Path) -> list[dict]:
    return [json.loads(l) for l in Path(p).open() if l.strip()]


def log(*a: Any) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    line = time.strftime("%F %T ") + " ".join(str(x) for x in a)
    if sys.stdout.isatty():  # the driver redirects stdout into run.log; avoid double lines
        print(line, flush=True)
    with (OUT / "run.log").open("a") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------- labels (stage 24 rules + one extension)
def day_word(date: str) -> str | None:
    """The single task-2 day word inside a MASSIVE date slot ("next sunday" -> sunday, "tomorrow's" -> tomorrow); else None."""
    from tool_lm.distill import stage24 as S24

    hit = [t for t in re.findall(r"[a-z]+", date.lower()) if t in S24.DAYS]
    return hit[0] if len(hit) == 1 else None


def map_row(r: dict[str, Any]) -> tuple[str, str] | None:
    from tool_lm.distill import stage24 as S24
    from tool_lm.distill import t2_spec as S

    m = S24.map_row(r)
    if m is not None or r["intent"] != "calendar_set":
        return m
    s = S24.slots(r["annot_utt"])
    d = day_word(s.get("date", "")) if "event_name" in s and s.get("date") else None
    if d is None:
        return None
    if re.search(r"\bremind", r["utt"]):
        return "set_reminder", S.canon("set_reminder", {"text": s["event_name"], "day": d})
    return "create_event", S.canon("create_event", {"title": s["event_name"], "day": d})


def eligible(records: list[dict], used_ids: set[str], used_utts: set[str]) -> dict[str, list[dict]]:
    seen: set[str] = set(used_utts)
    by: dict[str, list[dict]] = {}
    for x in records:
        m = map_row(x)
        key = x["utt"].strip().lower()
        if m is None or key in seen or x["id"] in used_ids or len(x["utt"]) > 2000:
            continue
        seen.add(key)
        cls, gold = m
        by.setdefault(cls, []).append({"input": x["utt"].strip(), "target": gold, "kind": cls, "massive_id": x["id"],
                                       "intent": x["intent"], "scenario": x["scenario"], "partition": x["partition"]})
    return by


def quotas(avail: dict[str, int]) -> tuple[dict[str, int], dict[str, int]]:
    """Scarce classes: every unused item, split floor/ceil between dev and test2. out_of_scope: 25% of each set (stage 24 share)."""
    dev = {c: avail.get(c, 0) // 2 for c in SCARCE}
    t2 = {c: avail.get(c, 0) - dev[c] for c in SCARCE}
    dev["out_of_scope"] = round(sum(dev.values()) / 3)
    t2["out_of_scope"] = round(sum(t2.values()) / 3)
    return dev, t2


def split(by: dict[str, list[dict]], seed: int = SEED) -> tuple[list[dict], list[dict]]:
    from tool_lm.distill import stage24 as S24

    r = random.Random(seed)
    qd, qt = quotas({c: len(v) for c, v in by.items()})
    dev: list[dict] = []
    t2: list[dict] = []
    for c in SCARCE:
        pool = sorted(by.get(c, []), key=lambda z: int(z["massive_id"]))
        r.shuffle(pool)
        dev += pool[: qd[c]]
        t2 += pool[qd[c] : qd[c] + qt[c]]
    per = {sc: sorted((z for z in by.get("out_of_scope", []) if z["scenario"] == sc), key=lambda z: int(z["massive_id"]))
           for sc in S24.OOS_SCENARIOS}
    for lst in per.values():
        r.shuffle(lst)
    rr: list[dict] = []
    i = 0
    while len(rr) < qd["out_of_scope"] + qt["out_of_scope"]:
        for sc in S24.OOS_SCENARIOS:
            if i < len(per[sc]):
                rr.append(per[sc][i])
        i += 1
    dev += rr[0::2][: qd["out_of_scope"]]
    t2 += rr[1::2][: qt["out_of_scope"]]
    r.shuffle(dev)
    r.shuffle(t2)
    return dev, t2


def pool_inputs(records: list[dict], used_ids: set[str], used_utts: set[str], seed: int = SEED) -> list[dict]:
    from tool_lm.distill import stage24 as S24

    r = random.Random(seed + 1)
    seen = set(used_utts)
    cand: dict[str, list[dict]] = {"in": [], "oos": []}
    for x in sorted(records, key=lambda z: int(z["id"])):
        key = x["utt"].strip().lower()
        if x["id"] in used_ids or key in seen or len(x["utt"]) > 2000:
            continue
        g = "in" if x["scenario"] in IN_SCEN else "oos" if x["scenario"] in S24.OOS_SCENARIOS else None
        if g is None:
            continue
        seen.add(key)
        cand[g].append({"input": x["utt"].strip(), "massive_id": x["id"], "scenario": x["scenario"]})
    for v in cand.values():
        r.shuffle(v)
    out = cand["in"][:POOL_IN] + cand["oos"][:POOL_OOS]
    r.shuffle(out)
    return out


# ---------------------------------------------------------------- 1. prereg, 2. build
PREREG_BODY = {
    "question": "Can an automatic, label-free fix make teacher data help on human-written requests (MASSIVE en-US)?",
    "data_note": ("MASSIVE en-US has only 57 unused create_event/set_reminder items after stage 24 (84 with the day-word extension). "
                  "So dev and test2 cannot hold 400 items at stage 24's quotas: each takes half of every unused item of the 4 in-scope "
                  "classes, and out_of_scope is 25% of each set, as in stage 24. Sizes are about 210 each, not 400."),
    "label_rules": ("stage24.map_row, plus: calendar_set with event_name and a date slot that contains exactly one task-2 day word "
                    "(e.g. 'next sunday', \"tomorrow's\") -> create_event / set_reminder ('remind' in the utterance) with that day word"),
    "splits": {"massive_dev": "every choice below; scored as often as needed",
               "massive_test2": "frozen with sha256 right after it is built; each arm scored once",
               "pool": f"inputs only, {POOL_IN} from scenarios {IN_SCEN} + {POOL_OOS} from stage 24's out-of-scope scenarios; "
                       "rule labels never computed for training; all three disjoint by massive_id and utterance from each other and from stage 24's test"},
    "student": "SpanBiLSTM, stage 18 CFG, BIO loss masked on abstain items, seeds (42, 1, 2), avg_prob ensemble",
    "ab_scale": "multiply the ensemble's averaged probability of every abstain:* label by s before argmax; s in (1.0, 0.75, 0.5, 0.25, 0.1)",
    "arms": {
        "baseline_s24": "n=0 ensemble (stage 19 ckpts), s=1.0, unchanged (reference)",
        "primary_s24": "masked n=2670 ensemble (stage 22 ckpts), s=1.0, unchanged (reference)",
        "baseline_dev": "n=0 ensemble with s chosen on massive_dev (the fair baseline)",
        "A": "masked n=2670 ensemble with s chosen on massive_dev (zero training)",
        "B": "retrained: rule train + stage 21 pool[:2670] + teacher-labelled MASSIVE pool (valid, alignable labels only), 3 seeds, s=1.0",
        "C": "B with s chosen on massive_dev",
        "teacher": "Qwen3-8B-4bit, stage 16 few-shot labeler (fewshot seed 42)",
    },
    "selection": "checkpoint (epoch) selection for B on val_hard exact, as in stages 22/23; every ab_scale and the arm choice on massive_dev only",
    "dev_choice_rule": ("for each of baseline, A, C: s = argmax massive_dev label accuracy (tie -> larger s); chosen arm = argmax "
                        "massive_dev label accuracy over {A, B, C} (tie -> A, then B, then C)"),
    "primary_test": ("chosen arm vs baseline_dev on massive_test2, label accuracy, exact two-sided McNemar, alpha 0.05; "
                     "95% paired bootstrap CI (10000 resamples, seed 25) on the accuracy difference. GO if chosen > baseline_dev and p < 0.05; "
                     "KILL if chosen <= baseline_dev; else not significant"),
    "secondary": ("chosen arm vs baseline_s24 and vs primary_s24 (McNemar); per-class accuracy; class-balanced (macro) label accuracy; "
                  "day accuracy on tool items; exact match; abstain rate; teacher; cost (teacher GPU min, student CPU min)"),
    "diagnostic": "chosen arm on synthetic test_v3 (already used in stage 23): no claim, only a check that nothing broke",
}


def cmd_prereg() -> None:
    from tool_lm.distill import stage16 as S16

    if PREREG.exists():
        raise SystemExit(f"{PREREG} exists; refusing to overwrite")
    assert not TEST2.exists() and not DEV.exists()
    OUT.mkdir(parents=True, exist_ok=True)
    PREREG.write_text(json.dumps({**PREREG_BODY, "git": S16.git_hash(), "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2))
    log("prereg written", S16.sha(PREREG))


def cmd_build() -> None:
    from tool_lm.distill import stage16 as S16
    from tool_lm.distill import stage24 as S24

    assert PREREG.exists(), "write prereg first"
    if TEST2.exists():
        raise SystemExit(f"{TEST2} is frozen; refusing to overwrite")
    S24.check()
    assert S16.sha(S24.OUT / "raw" / "massive-1.1.tar.gz") == S24.RAW_TAR_SHA
    recs = S24.rows(S24.RAW)
    s24 = S24.rows(S24.TEST)
    ids0, utts0 = {r["massive_id"] for r in s24}, {r["input"].lower() for r in s24}
    by = eligible(recs, ids0, utts0)
    dev, t2 = split(by)
    S16.write(DEV, dev)
    S16.write(TEST2, t2)
    sha_t2 = S16.sha(TEST2)
    used_ids = ids0 | {r["massive_id"] for r in dev + t2}
    used_utts = utts0 | {r["input"].lower() for r in dev + t2}
    pool = pool_inputs(recs, used_ids, used_utts)
    S16.write(POOL, pool)
    man = {"prereg_sha256": S16.sha(PREREG), "test2_sha256": sha_t2, "dev_sha256": S16.sha(DEV), "pool_sha256": S16.sha(POOL),
           "s24_test_sha256": S16.sha(S24.TEST), "archive_sha256": S24.RAW_TAR_SHA,
           "available_unused": {c: len(v) for c, v in by.items()},
           "dev_by_class": dict(Counter(r["kind"] for r in dev)), "test2_by_class": dict(Counter(r["kind"] for r in t2)),
           "pool_by_scenario": dict(Counter(r["scenario"] for r in pool)), "n_dev": len(dev), "n_test2": len(t2), "n_pool": len(pool),
           "seed": SEED, "git": S16.git_hash(), "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    MAN.write_text(json.dumps(man, indent=2))
    log("built", json.dumps({k: man[k] for k in ("n_dev", "n_test2", "n_pool", "dev_by_class", "test2_by_class", "test2_sha256")}))


def check() -> None:
    from tool_lm.distill import stage16 as S16

    man = json.loads(MAN.read_text())
    assert S16.sha(TEST2) == man["test2_sha256"], "massive_test2 changed"
    assert S16.sha(PREREG) == man["prereg_sha256"], "prereg.json changed"
    assert S16.sha(DEV) == man["dev_sha256"] and S16.sha(POOL) == man["pool_sha256"], "dev or pool changed"


# ---------------------------------------------------------------- 3. teacher (MLX, alone)
def cmd_teacher() -> None:
    from tool_lm.distill import t2_teacher as T

    check()
    T.TD = TD
    TD.mkdir(parents=True, exist_ok=True)
    jobs = [("pool", [r["input"] for r in rows(POOL)]), ("test2", [r["input"] for r in rows(TEST2)])]
    todo_all = []
    for name, texts in jobs:
        prog = TD / f"{name}_progress.jsonl"
        done = {s for b in (rows(prog) if prog.exists() else []) for s in b["keys"]}
        todo_all.append((name, [x for x in texts if x not in done]))
    if not any(t for _, t in todo_all):
        log("teacher: nothing to do")
        return
    t = T.Teacher(42)
    lab = T.Labeler(t, fewshot_seed=42)
    for name, todo in todo_all:
        outp, prog = TD / f"{name}_labels.jsonl", TD / f"{name}_progress.jsonl"
        for i in range(0, len(todo), BATCH):
            ch, t0 = todo[i:i + BATCH], time.time()
            res = [x or (None, "") for x in T.run_safe(lab.label, ch, name)]
            secs = time.time() - t0
            T.append(outp, [{"input": x, "teacher": l, "raw": raw} for x, (l, raw) in zip(ch, res)])
            T.log_batch(prog, ch, secs)
            T.add_cost(f"{name}_label", secs)
            if (i // BATCH) % 25 == 0:
                log(f"teacher {name} {i + len(ch)}/{len(todo)}")
    log("teacher done", json.loads((TD / "cost.json").read_text()))


# ---------------------------------------------------------------- 4. train arm B (CPU)
def teacher_pool_rows() -> list[dict]:
    from tool_lm.distill import t2_span as P

    out = []
    for r in rows(TD / "pool_labels.jsonl"):
        if not r["teacher"]:
            continue
        row = {"input": r["input"], "target": r["teacher"], "kind": "massive_teacher", "pool": "s25"}
        if P._rows_xy([row])[0] is not None:  # label-free filter: slot values must be verbatim spans of the request
            out.append(row)
    return out


def cmd_train() -> None:
    from tool_lm.distill import stage16 as S16
    from tool_lm.distill import stage18 as S18
    from tool_lm.distill import stage21 as S21
    from tool_lm.distill import t2_span as P

    check()
    S21.check_v2()
    assert S16.sha(S21.OUT / "pool.jsonl") == S21._man()["pool_sha256"], "stage 21 pool changed"
    extra = teacher_pool_rows()
    base, pool, vh = rows(S16.DATA / "train.jsonl"), rows(S21.OUT / "pool.jsonl"), rows(S18.VH)
    train = base + pool[:2670] + extra
    for seed in SEEDS:
        d = Path(f"{CKPT['B']}_s{seed}")
        if (d / "result.json").exists() and (d / "best.pt").exists():
            continue
        t0 = time.time()
        st = P.SpanBiLSTM(seed=seed, mask_abstain_tags=True, **S18.CFG).fit(train, vh, d)
        fit_s = time.time() - t0
        mvh, _ = S16.score([r["target"] for r in vh], st.predict([r["input"] for r in vh]))
        res = {"n_rule": len(base), "n_s21_pool": 2670, "n_massive_teacher": len(extra), "seed": seed, "val_hard": mvh,
               "best_epoch": st.best_epoch, "fit_s": round(fit_s, 1)}
        (d / "result.json").write_text(json.dumps(res, indent=2))
        log(f"trained B s={seed} val_hard={mvh['exact']:.2f} ep={st.best_epoch} fit={fit_s:.0f}s extra={len(extra)}")


# ---------------------------------------------------------------- scoring helpers
def load_family(name: str) -> tuple[list, list[float]]:
    from tool_lm.distill import stage20 as E

    models = [E.load(Path(f"{CKPT[name]}_s{s}") / "best.pt") for s in SEEDS]
    vhx = [json.loads((Path(f"{CKPT[name]}_s{s}") / "result.json").read_text())["val_hard"]["exact"] for s in SEEDS]
    return models, vhx


def scaled_preds(models: list, texts: list[str], scales: tuple[float, ...]) -> dict[float, list[str]]:
    """avg_prob ensemble decode with abstain probabilities scaled by s (s=1.0 is exactly stage 20's avg_prob)."""
    import torch

    from tool_lm.distill import stage20 as E
    from tool_lm.distill import t2_spec as S

    ps = [E.probs(m, texts) for m in models]
    labels, tags = models[0].labels, models[0].tags
    ab = torch.tensor([l.startswith("abstain") for l in labels])
    out: dict[float, list[str]] = {s: [] for s in scales}
    for i, x in enumerate(texts):
        pc = torch.stack([p[i][0] for p in ps]).mean(0)
        pt = torch.stack([p[i][1] for p in ps]).mean(0)
        spans = S.decode_spans(x, [tags[j] for j in pt.argmax(-1).tolist()])
        for s in scales:
            out[s].append(S.assemble(labels[int(torch.where(ab, pc * s, pc).argmax())], spans))
    return out


def metrics(items: list[dict], preds: list[str]) -> tuple[dict[str, Any], list[bool]]:
    from tool_lm.distill import stage16 as S16
    from tool_lm.distill import stage24 as S24

    golds = [r["target"] for r in items]
    m, _ = S16.score(golds, preds)
    ok = S24.label_ok(golds, preds)
    per = {k: round(100 * mean(o for o, r in zip(ok, items) if r["kind"] == k), 2) for k in CLASSES if any(r["kind"] == k for r in items)}
    day = []
    for r, p in zip(items, preds):
        if r["kind"] in ("create_event", "set_reminder"):
            c = S16.S.validate(p or "")
            day.append(bool(c.valid_json and isinstance(c.obj, dict) and isinstance(c.obj.get("args"), dict)
                            and c.obj["args"].get("day") == json.loads(r["target"])["args"]["day"]))
    abst = [S24._pred_label(p).startswith("abstain") for p in preds]
    tool_items = [a for a, r in zip(abst, items) if r["kind"] in ("create_event", "set_reminder")]
    return {"label_acc": round(100 * mean(ok), 2), "macro_label_acc": round(mean(per.values()), 2), "exact": m["exact"],
            "per_class_label_acc": per, "day_acc_tool_items": round(100 * mean(day), 2) if day else None,
            "abstain_rate": round(100 * mean(abst), 2), "abstain_on_tool_items": sum(tool_items), "n_tool_items": len(tool_items)}, ok


def best_scale(accs: dict[float, float]) -> float:
    return max(accs, key=lambda s: (accs[s], s))


# ---------------------------------------------------------------- 5. dev choices
def cmd_dev() -> None:
    check()
    dev = rows(DEV)
    texts = [r["input"] for r in dev]
    out: dict[str, Any] = {"dev_sha256": json.loads(MAN.read_text())["dev_sha256"], "families": {}}
    for fam in ("baseline", "primary", "B"):
        models, _ = load_family(fam)
        P = scaled_preds(models, texts, SCALES)
        out["families"][fam] = {str(s): metrics(dev, P[s])[0] for s in SCALES}
    acc = {fam: {s: out["families"][fam][str(s)]["label_acc"] for s in SCALES} for fam in out["families"]}
    ch = {"baseline_dev": best_scale(acc["baseline"]), "A": best_scale(acc["primary"]), "B": 1.0, "C": best_scale(acc["B"])}
    fam_of = {"A": "primary", "B": "B", "C": "B"}
    arm_acc = {a: acc[fam_of[a]][ch[a]] for a in ("A", "B", "C")}
    chosen = max(("A", "B", "C"), key=lambda a: (arm_acc[a], -("A", "B", "C").index(a)))
    out.update({"scales": ch, "arm_dev_label_acc": arm_acc, "baseline_dev_label_acc": acc["baseline"][ch["baseline_dev"]], "chosen": chosen,
                "rule": PREREG_BODY["dev_choice_rule"]})
    (OUT / "dev.json").write_text(json.dumps(out, indent=2))
    log("dev:", json.dumps({k: out[k] for k in ("scales", "arm_dev_label_acc", "baseline_dev_label_acc", "chosen")}))


# ---------------------------------------------------------------- 6. test2, once
def test_arms() -> dict[str, tuple[str, float]]:
    ch = json.loads((OUT / "dev.json").read_text())["scales"]
    return {"baseline_s24": ("baseline", 1.0), "primary_s24": ("primary", 1.0), "baseline_dev": ("baseline", ch["baseline_dev"]),
            "A": ("primary", ch["A"]), "B": ("B", 1.0), "C": ("B", ch["C"])}


def cmd_test() -> None:
    from tool_lm.distill import stage16 as S16

    pd = OUT / "preds"
    pd.mkdir(parents=True, exist_ok=True)
    arms = test_arms()
    if all((pd / f"{a}.jsonl").exists() for a in arms):
        raise SystemExit("massive_test2 already scored; refusing to score again")
    check()
    t2 = rows(TEST2)
    texts = [r["input"] for r in t2]
    for fam in ("baseline", "primary", "B"):
        need = {a: s for a, (f, s) in arms.items() if f == fam and not (pd / f"{a}.jsonl").exists()}
        if not need:
            continue
        models, _ = load_family(fam)
        t0 = time.time()
        P = scaled_preds(models, texts, tuple(sorted(set(need.values()), reverse=True)))
        cpu = time.time() - t0
        for a, s in need.items():
            check()
            S16.write(pd / f"{a}.jsonl", [{"input": r["input"], "gold": r["target"], "kind": r["kind"], "pred": p} for r, p in zip(t2, P[s])])
            log(f"scored {a} on massive_test2 (family {fam}, s={s}, inference {cpu:.1f}s)")


# ---------------------------------------------------------------- 7. report
def boot_ci(a: list[bool], b: list[bool], n: int = BOOT, seed: int = SEED) -> list[float]:
    r = random.Random(seed)
    k = len(a)
    d = []
    for _ in range(n):
        idx = [r.randrange(k) for _ in range(k)]
        d.append(100 * (sum(b[i] for i in idx) - sum(a[i] for i in idx)) / k)
    d.sort()
    return [round(d[int(0.025 * n)], 2), round(d[int(0.975 * n) - 1], 2)]


def v3_diagnostic(fam: str, s: float) -> dict[str, Any]:
    from tool_lm.distill import stage16 as S16
    from tool_lm.distill import stage23 as S23
    from tool_lm.distill import stage24 as S24

    S23.check_v3()
    v3 = rows(S23.TV3)
    golds, texts = [r["target"] for r in v3], [r["input"] for r in v3]
    models, _ = load_family(fam)
    preds = scaled_preds(models, texts, (s,))[s]
    m, ok = S16.score(golds, preds)
    old = {x["input"]: x["pred"] for x in rows(S23.OUT / "preds" / "primary.jsonl")}
    oldp = [old[x] for x in texts]
    mo, oko = S16.score(golds, oldp)
    la, lo = S24.label_ok(golds, preds), S24.label_ok(golds, oldp)
    return {"note": "diagnostic only; test_v3 was already used in stage 23", "family": fam, "ab_scale": s,
            "exact": m["exact"], "label_acc": round(100 * mean(la), 2), "s23_primary_exact": mo["exact"],
            "s23_primary_label_acc": round(100 * mean(lo), 2), "mcnemar_exact_vs_s23_primary": S16.mcnemar(oko, ok)}


def cmd_report() -> None:
    from tool_lm.distill import stage16 as S16

    check()
    t2 = rows(TEST2)
    dev = json.loads((OUT / "dev.json").read_text())
    arms = test_arms()
    P = {a: [x["pred"] for x in rows(OUT / "preds" / f"{a}.jsonl")] for a in arms}
    tl = {r["input"]: r["teacher"] for r in rows(TD / "test2_labels.jsonl")}
    P["teacher"] = [tl.get(r["input"]) or "" for r in t2]
    rep: dict[str, Any] = {"n_test2": len(t2), "test2_sha256": S16.sha(TEST2), "prereg_sha256": S16.sha(PREREG), "git": S16.git_hash(),
                           "manifest": json.loads(MAN.read_text()), "prereg": json.loads(PREREG.read_text()), "dev": dev,
                           "arms": {a: {"family": f, "ab_scale": s} for a, (f, s) in arms.items()}, "seeds": SEEDS, "predictors": {}}
    OK = {}
    for name, preds in P.items():
        rep["predictors"][name], OK[name] = metrics(t2, preds)
    c = dev["chosen"]
    mc = S16.mcnemar(OK["baseline_dev"], OK[c])
    a_c, a_b = rep["predictors"][c]["label_acc"], rep["predictors"]["baseline_dev"]["label_acc"]
    rep["primary_test"] = {"chosen": c, "chosen_label_acc": a_c, "baseline_dev_label_acc": a_b, "mcnemar": mc,
                           "diff": round(a_c - a_b, 2), "ci95_diff": boot_ci(OK["baseline_dev"], OK[c]),
                           "verdict": "GO" if a_c > a_b and S16.exact_mcnemar_p(mc["fixed"], mc["broken"]) < 0.05 else "KILL" if a_c <= a_b else "not significant"}
    rep["mcnemar"] = {f"{x} vs {y}": S16.mcnemar(OK[y], OK[x]) for x, y in
                      [(c, "baseline_s24"), (c, "primary_s24"), ("A", "baseline_dev"), ("B", "baseline_dev"), ("C", "baseline_dev"),
                       ("primary_s24", "baseline_s24"), ("teacher", c)]}
    cost = json.loads((TD / "cost.json").read_text())
    fit = [json.loads((Path(f"{CKPT['B']}_s{s}") / "result.json").read_text())["fit_s"] for s in SEEDS]
    rep["cost"] = {"teacher_gpu_min_pool": round(cost.get("pool_label", 0) / 60, 1), "teacher_gpu_min_test2": round(cost.get("test2_label", 0) / 60, 1),
                   "student_cpu_min_train_B": round(sum(fit) / 60, 1), "student_cpu_min_A": 0.0,
                   "n_teacher_pool_kept": len(teacher_pool_rows()), "n_pool": len(rows(POOL))}
    fam, s = arms[c]
    rep["test_v3_diagnostic"] = v3_diagnostic(fam, s)
    (OUT / "report.json").write_text(json.dumps(rep, indent=2))
    write_results(rep)
    log("report:", json.dumps(rep["primary_test"]))


def write_results(rep: dict[str, Any]) -> None:
    man, dev, pt = rep["manifest"], rep["dev"], rep["primary_test"]
    L = ["# Stage 25: label-free fix for over-abstention on human-written requests (MASSIVE en-US)", "",
         "Auto-written by `python -m tool_lm.distill.stage25 report`. Gold labels are rule proxies over MASSIVE's human annotations; "
         "they were never used for training.", "",
         "## Setup",
         f"- Pre-registration: `prereg.json` (sha256 `{rep['prereg_sha256'][:16]}…`), written before any split existed.",
         f"- `massive_test2`: {rep['n_test2']} items, sha256 `{rep['test2_sha256']}`, classes {man['test2_by_class']}. Each arm scored once.",
         f"- `massive_dev`: {man['n_dev']} items, classes {man['dev_by_class']}. Every choice was made here.",
         f"- Unlabeled pool: {man['n_pool']} inputs {man['pool_by_scenario']}; teacher labels kept after the verbatim-span filter: "
         f"{rep['cost']['n_teacher_pool_kept']}.",
         "- Sizes are ~210, not 400: en-US MASSIVE has only 84 unused tool items after stage 24 (with the pre-registered day-word extension).",
         f"- Dev choices: ab_scale {dev['scales']}; dev label acc of arms {dev['arm_dev_label_acc']}, baseline_dev "
         f"{dev['baseline_dev_label_acc']}; chosen arm **{dev['chosen']}**.", "",
         "## Results on massive_test2 (raw greedy; ab_scale only rescales the ensemble's abstain probability)", "",
         "| Predictor | ab_scale | Label acc | Macro label acc | Exact (secondary) | Day acc (tool items) | Abstain rate | "
         + " | ".join(CLASSES) + " |", "|---|---|---|---|---|---|---|" + "---|" * len(CLASSES)]
    for name, p in rep["predictors"].items():
        s = rep["arms"].get(name, {}).get("ab_scale", "-")
        L.append(f"| {name} | {s} | {p['label_acc']} | {p['macro_label_acc']} | {p['exact']} | {p['day_acc_tool_items']} | {p['abstain_rate']} | "
                 + " | ".join(str(p["per_class_label_acc"].get(k)) for k in CLASSES) + " |")
    L += ["", "## Pre-registered primary test",
          f"- {pt['chosen']} {pt['chosen_label_acc']} vs baseline_dev {pt['baseline_dev_label_acc']} (diff {pt['diff']}, 95% CI {pt['ci95_diff']}), "
          f"McNemar {pt['mcnemar']['fixed']}/{pt['mcnemar']['broken']}, p = {pt['mcnemar']['p']} → **{pt['verdict']}**.", "",
          "## Other comparisons (McNemar fixed/broken, p; first arm vs second)"]
    L += [f"- {k}: {v['fixed']}/{v['broken']}, p = {v['p']}" for k, v in rep["mcnemar"].items()]
    co, v3 = rep["cost"], rep["test_v3_diagnostic"]
    L += ["", "## Cost",
          f"- Teacher GPU: {co['teacher_gpu_min_pool']} min to label the pool (arm B/C data), {co['teacher_gpu_min_test2']} min to label test2 (scoring only).",
          f"- Student CPU: arm A 0 min (no training); arm B/C {co['student_cpu_min_train_B']} min for 3 seeds.", "",
          "## Diagnostic: chosen arm on synthetic test_v3 (already used; no claim)",
          f"- {v3['family']} at ab_scale {v3['ab_scale']}: exact {v3['exact']}, label acc {v3['label_acc']} vs stage 23 primary exact "
          f"{v3['s23_primary_exact']}, label acc {v3['s23_primary_label_acc']}; exact McNemar {v3['mcnemar_exact_vs_s23_primary']}.", "",
          "## Caveats",
          "- Label-level proxy gold; MASSIVE slot conventions differ from task 2, so exact match is secondary.",
          "- Tool items are only ~20% of test2 (data limit), vs 50% in stage 24; macro accuracy is shown for a class-balanced view.",
          "- The pool comes from MASSIVE scenarios, so arm B/C sees human phrasing from the same corpus as the test (different items).",
          "", "MASSIVE: FitzGerald et al. 2022, CC BY 4.0 (built on SLURP, Bastianelli et al. 2020).", ""]
    (OUT / "RESULTS.md").write_text("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["prereg", "build", "teacher", "train", "dev", "test", "report"])
    a = ap.parse_args()
    {"prereg": cmd_prereg, "build": cmd_build, "teacher": cmd_teacher, "train": cmd_train, "dev": cmd_dev, "test": cmd_test,
     "report": cmd_report}[a.cmd]()


if __name__ == "__main__":
    main()
