"""Stage 24: does the task-2 recipe transfer to human-written requests? A label-level test built from MASSIVE (en-US).

  python -m tool_lm.distill.stage24 build     # rules map MASSIVE intents/slots to task-2 labels; sample 400; freeze sha + prereg
  python -m tool_lm.distill.stage24 teacher   # the teacher labels the 400 once (MLX, batch 4, saved per batch)
  python -m tool_lm.distill.stage24 score     # existing student checkpoints, each predictor scored once (no training)
  python -m tool_lm.distill.stage24 report    # report.json + RESULTS.md, against the pre-registered criteria

MASSIVE 1.1 (Amazon, CC BY 4.0): utterances written by crowd workers, intents and slots annotated by people. No item is
labelled by hand here: task-2 gold labels come from fixed rules over MASSIVE's own intent and slot annotations (proxy gold).
Primary metric is label accuracy (tool or abstain reason); argument exact match is secondary because MASSIVE's slot
conventions (e.g. event_name "gym" in "remind me to go to the gym") differ from task 2's.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

OUT = Path("runs/distill_s24_massive")
RAW = OUT / "raw" / "1.1" / "data" / "en-US.jsonl"
RAW_TAR_SHA = "4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577"
TEST = OUT / "massive_test.frozen.jsonl"
SLOT_RE = re.compile(r"\[(\w+) : ([^\]]+)\]")
DAYS = {"today", "tomorrow", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}
OOS_SCENARIOS = ("weather", "email", "transport", "takeaway", "news", "social", "qa", "recommendation", "cooking")
QUOTA = {"create_event": 100, "set_reminder": 100, "missing_calendar": 50, "missing_volume": 50, "out_of_scope": 100}
SEED = 24
BATCH = 4

PREREG = {
    "question": "Does the task-2 recipe (rule data + teacher data + span student) carry over to human-written requests?",
    "test": "400 MASSIVE en-US utterances (all partitions; no student or teacher ever trained on MASSIVE), labels by the rules in map_row",
    "primary_metric": "label accuracy: tool name, or abstain reason, equal to the rule label (stage16.score tool_acc)",
    "arms": {
        "primary": "masked n=2670 3-seed avg_prob ensemble (stage 22 checkpoints; the stage 23 primary arm)",
        "baseline": "n=0 3-seed avg_prob ensemble (stage 19 checkpoints: rule data only, no teacher data)",
        "unmasked_2670": "n=2670 3-seed avg_prob ensemble (stage 19 checkpoints)",
        "masked_2670_singles": "each masked n=2670 seed alone (mean, sd, per seed)",
        "teacher": "Qwen3-8B-4bit with the stage 16 few-shot labeler (fewshot seed 42)",
    },
    "Q1_teacher_data_transfers": "GO if primary label acc > baseline and exact two-sided McNemar p < 0.05; KILL (teacher data does not help on human text) if primary <= baseline",
    "Q2_gap_to_teacher": ("ratio = primary label acc / teacher label acc on MASSIVE, compared with the same ratio on test_v3 (stage 23 saved predictions, "
                          "not re-scored). GO (recipe transfers) if MASSIVE ratio >= test_v3 ratio - 10 points; KILL the claim 'the recipe generalizes "
                          "beyond its own generator' if MASSIVE ratio < test_v3 ratio - 20 points; between: ITERATE"),
    "secondary": "exact match and day-slot accuracy on tool items (convention-dependent), per-class label accuracy, confusion counts",
    "scoring_once": "each predictor scored on the frozen file once (sha checked first); predictions saved; a rerun refuses to overwrite",
    "no_training": "no training, no new teacher data; only existing checkpoints",
}


def rows(p: Path) -> list[dict]:
    return [json.loads(l) for l in Path(p).open() if l.strip()]


def slots(annot: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in SLOT_RE.findall(annot):
        out.setdefault(k, v.strip())
    return out


def map_row(r: dict[str, Any]) -> tuple[str, str] | None:
    """MASSIVE record -> (class, task-2 gold JSON) by fixed rules; None if the record is out of this test's scope."""
    from tool_lm.distill import t2_spec as S

    s = slots(r["annot_utt"])
    intent, utt = r["intent"], r["utt"]
    day = s.get("date", "").lower()
    if intent == "calendar_set" and "event_name" in s and day in DAYS:
        if re.search(r"\bremind", utt):
            return "set_reminder", S.canon("set_reminder", {"text": s["event_name"], "day": day})
        return "create_event", S.canon("create_event", {"title": s["event_name"], "day": day})
    if intent == "calendar_set" and "event_name" in s and "date" not in s and "time" not in s:
        return "missing_calendar", S.abstain("missing_argument")
    if intent in ("audio_volume_up", "audio_volume_down", "audio_volume_other") and "volume" in utt and not re.search(r"\d", utt):
        return "missing_volume", S.abstain("missing_argument")
    if r["scenario"] in OOS_SCENARIOS:
        return "out_of_scope", S.abstain("out_of_scope")
    return None


def sample(records: list[dict], seed: int = SEED, quota: dict[str, int] = QUOTA) -> list[dict]:
    """Stratified draw by class (out_of_scope also spread evenly over its scenarios); unique utterances; fixed seed."""
    r = random.Random(seed)
    seen: set[str] = set()
    by: dict[str, list[dict]] = {}
    for x in records:
        m = map_row(x)
        key = x["utt"].strip().lower()
        if m is None or key in seen or len(x["utt"]) > 2000:
            continue
        seen.add(key)
        cls, gold = m
        by.setdefault(cls, []).append({"input": x["utt"].strip(), "target": gold, "kind": cls, "massive_id": x["id"],
                                       "intent": x["intent"], "scenario": x["scenario"], "partition": x["partition"]})
    out: list[dict] = []
    for cls, n in quota.items():
        pool = sorted(by.get(cls, []), key=lambda z: int(z["massive_id"]))
        if cls == "out_of_scope":
            per = {sc: [z for z in pool if z["scenario"] == sc] for sc in OOS_SCENARIOS}
            take: list[dict] = []
            i = 0
            for lst in per.values():
                r.shuffle(lst)
            while len(take) < n:
                for sc in OOS_SCENARIOS:
                    if i < len(per[sc]) and len(take) < n:
                        take.append(per[sc][i])
                i += 1
            out += take
        else:
            r.shuffle(pool)
            out += pool[:n]
    r.shuffle(out)
    return out


def cmd_build() -> None:
    from tool_lm.distill import stage16 as S16

    if TEST.exists():
        raise SystemExit(f"{TEST} is frozen; refusing to overwrite")
    tar = OUT / "raw" / "massive-1.1.tar.gz"
    assert S16.sha(tar) == RAW_TAR_SHA, "MASSIVE archive changed"
    recs = rows(RAW)
    test = sample(recs)
    S16.write(TEST, test)
    avail = Counter(m[0] for m in (map_row(x) for x in recs) if m)
    man = {"n": len(test), "by_class": dict(Counter(x["kind"] for x in test)), "available_by_class": dict(avail),
           "by_scenario_oos": dict(Counter(x["scenario"] for x in test if x["kind"] == "out_of_scope")),
           "by_partition": dict(Counter(x["partition"] for x in test)), "seed": SEED, "sha256": S16.sha(TEST),
           "source": "MASSIVE 1.1 en-US, CC BY 4.0, https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz",
           "archive_sha256": RAW_TAR_SHA, "git": S16.git_hash(), "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "prereg": PREREG}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps({k: man[k] for k in ("n", "by_class", "available_by_class", "by_partition", "sha256")}, indent=2))


def check() -> None:
    from tool_lm.distill import stage16 as S16

    assert S16.sha(TEST) == json.loads((OUT / "manifest.json").read_text())["sha256"], "MASSIVE test changed"


def cmd_teacher() -> None:
    from tool_lm.distill import t2_teacher as T

    check()
    T.TD = OUT / "teacher"
    T.TD.mkdir(parents=True, exist_ok=True)
    outp, prog = T.TD / "labels.jsonl", T.TD / "progress.jsonl"
    done = {s for b in (rows(prog) if prog.exists() else []) for s in b["keys"]}
    todo = [r for r in rows(TEST) if r["input"] not in done]
    if not todo:
        return
    t = T.Teacher(42)
    lab = T.Labeler(t, fewshot_seed=42)
    for i in range(0, len(todo), BATCH):
        ch, t0 = todo[i:i + BATCH], time.time()
        res = [x or (None, "") for x in T.run_safe(lab.label, [r["input"] for r in ch], "massive")]
        secs = time.time() - t0
        T.append(outp, [{"input": r["input"], "gold": r["target"], "kind": r["kind"], "teacher": l, "raw": raw} for r, (l, raw) in zip(ch, res)])
        T.log_batch(prog, [r["input"] for r in ch], secs)
        T.add_cost("massive_label", secs)
        print(f"massive label {i + len(ch)}/{len(todo)}", flush=True)


ARMS = {
    "primary": ("runs/distill_s22_mask_tags/arms/n2670", "avg_prob"),
    "baseline": ("runs/distill_s19_t2budget/arms/n0", "avg_prob"),
    "unmasked_2670": ("runs/distill_s19_t2budget/arms/n2670", "avg_prob"),
}
SEEDS = (42, 1, 2)


def cmd_score() -> None:
    from tool_lm.distill import stage16 as S16
    from tool_lm.distill import stage20 as E

    test = rows(TEST)
    texts = [r["input"] for r in test]
    pd = OUT / "preds"
    pd.mkdir(parents=True, exist_ok=True)

    def save(name: str, preds: list[str]) -> None:
        p = pd / f"{name}.jsonl"
        assert not p.exists(), f"{p} already scored"
        S16.write(p, [{"input": r["input"], "gold": r["target"], "kind": r["kind"], "pred": x} for r, x in zip(test, preds)])

    for name, (prefix, meth) in ARMS.items():
        if (pd / f"{name}.jsonl").exists():
            continue
        models = [E.load(Path(f"{prefix}_s{s}") / "best.pt") for s in SEEDS]
        vhx = [json.loads((Path(f"{prefix}_s{s}") / "result.json").read_text())["val_hard"]["exact"] for s in SEEDS]
        check()
        save(name, E.Ensemble(models, vhx).predict(texts, meth))
        if name == "primary":
            for s, m in zip(SEEDS, models):
                if not (pd / f"primary_single_s{s}.jsonl").exists():
                    check()
                    save(f"primary_single_s{s}", m.predict(texts))
        print("scored", name, flush=True)


def label_ok(golds: list[str], preds: list[str]) -> list[bool]:
    from tool_lm.distill import t2_spec as S

    out = []
    for g, p in zip(golds, preds):
        c = S.validate(p or "")
        po = c.obj if c.valid_json and isinstance(c.obj, dict) else None
        out.append(S.label_of(po) == S.label_of(json.loads(g)))
    return out


def _pred_label(p: str | None) -> str:
    from tool_lm.distill import t2_spec as S

    c = S.validate(p or "")
    return str(S.label_of(c.obj if c.valid_json and isinstance(c.obj, dict) else None))


def cmd_report() -> None:
    from statistics import mean, stdev

    from tool_lm.distill import stage16 as S16

    check()
    test = rows(TEST)
    golds = [r["target"] for r in test]
    P = {p.stem: [x["pred"] for x in rows(p)] for p in sorted((OUT / "preds").glob("*.jsonl"))}
    tl = {r["input"]: r["teacher"] for r in rows(OUT / "teacher" / "labels.jsonl")}
    P["teacher"] = [tl.get(r["input"]) or "" for r in test]
    rep: dict[str, Any] = {"n": len(test), "sha256": S16.sha(TEST), "git": S16.git_hash(), "prereg": PREREG, "predictors": {}}
    OK = {}
    for name, preds in P.items():
        m, ex = S16.score(golds, preds)
        ok = label_ok(golds, preds)
        OK[name] = ok
        per = {k: round(100 * mean(o for o, r in zip(ok, test) if r["kind"] == k), 2) for k in QUOTA}
        conf = Counter((r["kind"], _pred_label(p)) for r, p in zip(test, preds))
        tool_items = [i for i, r in enumerate(test) if r["kind"] in ("create_event", "set_reminder")]
        day_ok = []
        for i in tool_items:
            c = S16.S.validate(preds[i] or "")
            day_ok.append(bool(c.valid_json and isinstance(c.obj, dict) and isinstance(c.obj.get("args"), dict)
                               and c.obj["args"].get("day") == json.loads(golds[i])["args"]["day"]))
        rep["predictors"][name] = {"label_acc": round(100 * mean(ok), 2), "exact": m["exact"], "valid_json": m["valid_json"],
                                   "per_class_label_acc": per, "day_acc_tool_items": round(100 * mean(day_ok), 2),
                                   "confusion": {f"{a} -> {b}": n for (a, b), n in sorted(conf.items())}}
    singles = [rep["predictors"][f"primary_single_s{s}"]["label_acc"] for s in SEEDS if f"primary_single_s{s}" in rep["predictors"]]
    if len(singles) > 1:
        rep["primary_singles"] = {"mean": round(mean(singles), 2), "sd": round(stdev(singles), 2), "per_seed": singles}
    pr, te = rep["predictors"]["primary"]["label_acc"], rep["predictors"]["teacher"]["label_acc"]
    q1 = S16.mcnemar(OK["baseline"], OK["primary"])
    rep["Q1"] = {"primary": pr, "baseline": rep["predictors"]["baseline"]["label_acc"], "mcnemar_primary_vs_baseline": q1,
                 "verdict": "GO" if pr > rep["predictors"]["baseline"]["label_acc"] and S16.exact_mcnemar_p(q1["fixed"], q1["broken"]) < 0.05
                 else "KILL" if pr <= rep["predictors"]["baseline"]["label_acc"] else "not significant"}
    rep["vs_unmasked_2670"] = S16.mcnemar(OK["unmasked_2670"], OK["primary"])
    rep["teacher_vs_primary"] = S16.mcnemar(OK["primary"], OK["teacher"])
    ratio = round(100 * pr / te, 1) if te else None
    rep["Q2"] = {"massive_ratio": ratio, **_test_v3_ratio()}
    if rep["Q2"].get("test_v3_ratio") is not None and ratio is not None:
        d = ratio - rep["Q2"]["test_v3_ratio"]
        rep["Q2"]["diff_points"] = round(d, 1)
        rep["Q2"]["verdict"] = "GO" if d >= -10 else "KILL" if d < -20 else "ITERATE"
    (OUT / "report.json").write_text(json.dumps(rep, indent=2))
    write_results(rep)
    print(json.dumps({k: rep[k] for k in ("Q1", "Q2")}, indent=2))


def _test_v3_ratio() -> dict[str, Any]:
    """Label-accuracy ratio on test_v3 from stage 23's saved predictions (read, not re-scored)."""
    d = Path("runs/distill_s23_confirm")
    prim, tea = d / "preds" / "primary.jsonl", d / "teacher" / "test_v3_labels.jsonl"
    if not (prim.exists() and tea.exists()):
        return {"test_v3_ratio": None, "note": f"stage 23 files missing: {prim} / {tea}"}
    pr = rows(prim)
    t3 = {r["input"]: r for r in rows(d / "test_v3.frozen.jsonl")}
    gold = [t3[x["input"]]["target"] for x in pr]
    a = 100 * sum(label_ok(gold, [x["pred"] for x in pr])) / len(pr)
    tr = rows(tea)
    b = 100 * sum(label_ok([x["gold"] for x in tr], [x["teacher"] or "" for x in tr])) / len(tr)
    return {"test_v3_primary_label_acc": round(a, 2), "test_v3_teacher_label_acc": round(b, 2), "test_v3_ratio": round(100 * a / b, 1)}


def write_results(rep: dict[str, Any]) -> None:
    man = json.loads((OUT / "manifest.json").read_text())
    L = ["# Stage 24: task-2 recipe on human-written requests (MASSIVE en-US, label level)", "",
         "Auto-written by `python -m tool_lm.distill.stage24 report`. Gold labels are rule proxies over MASSIVE's human annotations.", "",
         "## Setup",
         f"- Test: {rep['n']} utterances, sha256 `{rep['sha256']}`, classes {man['by_class']}, partitions {man['by_partition']}.",
         "- Students: existing checkpoints, no training. Teacher: stage 16 few-shot labeler. Each predictor scored once.",
         "- Pre-registered criteria: `manifest.json` → `prereg` (written before any scoring).", "",
         "## Results", "",
         "| Predictor | Label acc | Exact (secondary) | Day acc (tool items) | " + " | ".join(QUOTA) + " |",
         "|---|---|---|---|" + "---|" * len(QUOTA)]
    for name, p in rep["predictors"].items():
        L.append(f"| {name} | {p['label_acc']} | {p['exact']} | {p['day_acc_tool_items']} | " + " | ".join(str(p["per_class_label_acc"][k]) for k in QUOTA) + " |")
    q1, q2 = rep["Q1"], rep["Q2"]
    L += ["", "## Pre-registered questions",
          f"- Q1 (teacher data helps on human text): primary {q1['primary']} vs baseline {q1['baseline']}, McNemar "
          f"{q1['mcnemar_primary_vs_baseline']['fixed']}/{q1['mcnemar_primary_vs_baseline']['broken']} p={q1['mcnemar_primary_vs_baseline']['p']} → **{q1['verdict']}**.",
          f"- Q2 (gap to teacher): MASSIVE ratio {q2.get('massive_ratio')} vs test_v3 ratio {q2.get('test_v3_ratio')} "
          f"(diff {q2.get('diff_points')} points) → **{q2.get('verdict', 'pending: stage 23 files missing')}**.",
          f"- primary vs unmasked n=2670: {rep['vs_unmasked_2670']}; teacher vs primary: {rep['teacher_vs_primary']}.",
          f"- primary singles: {rep.get('primary_singles')}.", "",
          "## Caveats",
          "- Label-level only; MASSIVE slot conventions differ from task 2, so exact match is shown but not used for claims.",
          "- Class mix (25/25/25/25 by design) differs from the synthetic tests; per-class accuracy is reported.",
          "- Out-of-scope items come from 9 MASSIVE scenarios chosen by rule; volume items without a number are 'missing_argument' by the task-2 spec.",
          "", "MASSIVE: FitzGerald et al. 2022, CC BY 4.0 (built on SLURP, Bastianelli et al. 2020).", ""]
    (OUT / "RESULTS.md").write_text("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["build", "teacher", "score", "report"])
    a = ap.parse_args()
    {"build": cmd_build, "teacher": cmd_teacher, "score": cmd_score, "report": cmd_report}[a.cmd]()


if __name__ == "__main__":
    main()
