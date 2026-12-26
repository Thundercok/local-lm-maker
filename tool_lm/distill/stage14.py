"""Stage 14: predict the LOGGED OUTCOME of a real RAT prompt (did the agent edit files, and how much) instead of a label.

Private data: reads the stage-13 split (git-ignored) and RAT's logs read-only; writes only under runs/distill_s14_outcome/.
No human labels, no teacher labels as gold.

Fixed before scoring:
  inputs    the stage-13 time split, unchanged (test sha256 9f245b8c...). Only the target is new.
  target    agent turns only (slash inputs from the history file are not agent turns and are left out):
              edits = yes if the matched session row has a diff touching >= 1 file;
                      no  if no diff AND runlog says the turn completed with no reject_reason;
                      unlabelled otherwise (failed/killed run without a diff, or no session row).
              size  = none | small | large; large = >= 4 files or >= 100 changed lines (stage-12 cut), small = any other diff.
            escalated is counted, not predicted (train has none).
  inputs to students  prompt text; `ctx` arms add: offered-option flag, prompt-length bucket, and the last 40 words of
            RAT's previous reply (as p_-prefixed word features), all known before the turn runs.
  students  linear n-gram (linear.py), wd on real val: edits_text, edits_ctx, size_text, size_ctx.
  baselines majority; keyword rule (yes if offered option or an edit verb, fixed list below); stage-11 `final` student
            mapped to edits (route_cheap/routine/complex -> yes; P(yes) = their summed probability).
  metrics   once on test: accuracy, macro-F1, AUROC (edits); accuracy, macro-F1 (size); escalate curve: tau = lowest
            confidence with >= 90% accuracy on covered val items, report test coverage + covered accuracy.
            McNemar: best student (by val accuracy) vs best baseline (by val accuracy), edits.

  python -m tool_lm.distill.stage14
"""

from __future__ import annotations

import collections
import hashlib
import json
import re
from pathlib import Path

import torch

from tool_lm.distill.linear import LinearStudent
from tool_lm.distill.real_sample import find_previous, previous_replies
from tool_lm.distill.spec import target_to_label
from tool_lm.distill.stage7 import mcnemar
from tool_lm.distill.stage12 import REPO, STATE, pct, runlog
from tool_lm.distill.stage13 import R as S13
from tool_lm.distill.stage13 import load_split, pick_tau

R = Path("runs/distill_s14_outcome")
EDIT_WORDS = ("fix", "add", "implement", "refactor", "update", "change", "write", "create", "remove", "delete", "rename",
              "move", "build", "make", "commit", "edit", "replace", "sửa", "thêm", "làm", "viết", "tạo", "xoá", "xóa", "đổi")


def size_of(files: int, lines: int) -> str:
    return "none" if files == 0 else "large" if files >= 4 or lines >= 100 else "small"


def targets(xs: list[dict], rl: dict) -> list[dict]:
    out = []
    for x in xs:
        if x["source"] == "history" or not x["matched"]:
            continue
        g = rl.get(x["id"], {})
        finished = g.get("completed") is True and not g.get("reject_reason")
        if x["files"] == 0 and not finished:
            continue
        out.append({**x, "edits": "yes" if x["files"] > 0 else "no", "size": size_of(x["files"], x["lines"]), "finished": finished})
    return out


def length_bucket(t: str) -> str:
    n = len(t.split())
    return "1" if n <= 2 else "2" if n <= 6 else "3" if n <= 20 else "4"


def with_ctx(x: dict, prev: str | None) -> str:
    tail = re.findall(r"[\w/.-]+", (prev or "").lower())[-40:]
    tags = f" zzoff{int(x['stratum'] == 'offered')} zzlen{length_bucket(x['prompt'])} zzprev{'none' if prev is None else 'empty' if not prev else 'yes'} "
    return x["prompt"] + tags + " ".join("p_" + w for w in tail)


def rule(x: dict) -> int:
    t = x["prompt"].lower()
    return int(x["stratum"] == "offered" or any(re.search(rf"(?<!\w){re.escape(w)}", t) for w in EDIT_WORDS))


def auroc(score: list[float], y: list[int]) -> float | None:
    pos = [s for s, v in zip(score, y) if v]
    neg = [s for s, v in zip(score, y) if not v]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 4)


def macro_f1(pred: list[str], gold: list[str]) -> float:
    f = []
    for c in sorted(set(gold) | set(pred)):
        tp = sum(p == c == g for p, g in zip(pred, gold))
        fp = sum(p == c != g for p, g in zip(pred, gold))
        fn = sum(g == c != p for p, g in zip(pred, gold))
        f.append(0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return round(100 * sum(f) / len(f), 2)


def curve(conf: list[float], ok: list[int]) -> list[dict]:
    out = []
    for q in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1):
        k = max(1, round(q * len(conf)))
        idx = sorted(range(len(conf)), key=lambda i: -conf[i])[:k]
        out.append({"coverage_pct": round(100 * q), "acc_pct": pct(sum(ok[i] for i in idx), k)})
    return out


def main() -> None:
    torch.set_num_threads(6)
    R.mkdir(parents=True, exist_ok=True)
    sha = (S13 / "test.sha256").read_text().strip()
    rl = runlog()
    split = {p: targets(load_split(p), rl) for p in ("train", "val", "test")}  # load_split checks the test sha
    index = previous_replies(STATE / "sessions")
    for xs in split.values():
        for x in xs:
            prev = find_previous({"timestamp": x["t"], "prompt_snippet": x["prompt"]}, index)
            x["ctx_text"] = with_ctx(x, prev)
            x["has_prev"] = prev is not None
    all_items = {p: load_split(p) for p in split}
    res: dict = {"test_sha256": sha, "inputs": "stage-13 split unchanged; only the target is new",
                 "items": {p: len(v) for p, v in all_items.items()},
                 "left_out": {p: {"history_slash": sum(x["source"] == "history" for x in all_items[p]),
                                  "no_session_row": sum(x["source"] != "history" and not x["matched"] for x in all_items[p]),
                                  "no_diff_not_finished": sum(x["source"] != "history" and x["matched"] and x["files"] == 0
                                                              and not (rl.get(x["id"], {}).get("completed") is True and not rl.get(x["id"], {}).get("reject_reason"))
                                                              for x in all_items[p])} for p in split},
                 "labelled": {p: len(v) for p, v in split.items()},
                 "edits": {p: dict(collections.Counter(x["edits"] for x in v)) for p, v in split.items()},
                 "size": {p: dict(collections.Counter(x["size"] for x in v)) for p, v in split.items()},
                 "diff_but_not_finished": {p: sum(x["edits"] == "yes" and not x["finished"] for x in v) for p, v in split.items()},
                 "escalated": {p: sum(x["escalated"] for x in v) for p, v in split.items()},
                 "offered_share": {p: pct(sum(x["stratum"] == "offered" for x in v), len(v)) for p, v in split.items()},
                 "edits_yes_rate_by_stratum_train": {s: pct(sum(x["edits"] == "yes" for x in split["train"] if x["stratum"] == s),
                                                         sum(x["stratum"] == s for x in split["train"]))
                                                     for s in sorted({x["stratum"] for x in split["train"]})},
                 "prev_reply_found": {p: pct(sum(x["has_prev"] for x in v), len(v)) for p, v in split.items()}}
    tr, va, te = split["train"], split["val"], split["test"]
    ye = {p: [int(x["edits"] == "yes") for x in v] for p, v in split.items()}
    E: dict = {}  # name -> dict(val_pred, test_pred, test_score)

    # baselines (edits)
    maj = collections.Counter(x["edits"] for x in tr).most_common(1)[0][0]
    E["majority"] = {"val": [int(maj == "yes")] * len(va), "test": [int(maj == "yes")] * len(te), "score": [0.5] * len(te)}
    E["keyword_rule"] = {"val": [rule(x) for x in va], "test": [rule(x) for x in te], "score": [float(rule(x)) for x in te]}
    fin = LinearStudent.load(Path("runs/distill_s12_real/student_final.pt"))
    repo_ix = [i for i, t in enumerate(fin.labels) if target_to_label(t) in REPO]

    def fin_edits(xs: list[dict]) -> tuple[list[int], list[float]]:
        p = fin.proba([x["prompt"] for x in xs])
        return [int(target_to_label(fin.labels[i]) in REPO) for i in p.argmax(1).tolist()], p[:, repo_ix].sum(1).tolist()

    E["final_mapped"] = {"val": fin_edits(va)[0], "test": fin_edits(te)[0], "score": fin_edits(te)[1]}

    # students
    size_res = {}
    for task in ("edits", "size"):
        for view in ("text", "ctx"):
            key = "prompt" if view == "text" else "ctx_text"
            rows = lambda xs: [{"input": x[key], "target": x[task]} for x in xs]
            s = LinearStudent().fit(rows(tr), rows(va))
            name = f"{task}_{view}"
            s.save(R / f"student_{name}.pt")
            pv, pt = s.proba([x[key] for x in va]), s.proba([x[key] for x in te])
            predv = [s.labels[i] for i in pv.argmax(1).tolist()]
            predt = [s.labels[i] for i in pt.argmax(1).tolist()]
            cv, ct = pv.max(1).values.tolist(), pt.max(1).values.tolist()
            okv = [int(a == x[task]) for a, x in zip(predv, va)]
            okt = [int(a == x[task]) for a, x in zip(predt, te)]
            tau = pick_tau(cv, okv)
            cov = [i for i in range(len(te)) if tau is not None and ct[i] >= tau]
            info = {"wd": s.wd, "val_acc_pct": pct(sum(okv), len(okv)), "test_acc_pct": pct(sum(okt), len(okt)),
                    "test_macro_f1": macro_f1(predt, [x[task] for x in te]), "tau": tau,
                    "test_coverage_pct": pct(len(cov), len(te)), "test_covered_acc_pct": pct(sum(okt[i] for i in cov), len(cov)),
                    "curve": curve(ct, okt), "pred": dict(collections.Counter(predt))}
            if task == "edits":
                yes = s.labels.index("yes")
                E[name] = {"val": [int(p == "yes") for p in predv], "test": [int(p == "yes") for p in predt],
                           "score": pt[:, yes].tolist(), "info": info}
            else:
                maj_s = collections.Counter(x["size"] for x in tr).most_common(1)[0][0]
                info["majority_test_acc_pct"] = pct(sum(x["size"] == maj_s for x in te), len(te))
                info["majority_macro_f1"] = macro_f1([maj_s] * len(te), [x["size"] for x in te])
                size_res[name] = info
            print(name, {k: info[k] for k in ("val_acc_pct", "test_acc_pct", "test_macro_f1", "tau", "test_coverage_pct", "test_covered_acc_pct")}, flush=True)

    edits_res = {}
    for name, e in E.items():
        okv = [int(a == b) for a, b in zip(e["val"], ye["val"])]
        okt = [int(a == b) for a, b in zip(e["test"], ye["test"])]
        e["okt"], e["val_acc"] = okt, sum(okv) / len(okv)
        edits_res[name] = {"val_acc_pct": pct(sum(okv), len(okv)), "test_acc_pct": pct(sum(okt), len(okt)),
                           "test_macro_f1": macro_f1([str(v) for v in e["test"]], [str(v) for v in ye["test"]]),
                           "test_auroc": auroc(e["score"], ye["test"]),
                           "test_yes_recall_pct": pct(sum(a for a, b in zip(e["test"], ye["test"]) if b), sum(ye["test"])),
                           "test_yes_precision_pct": pct(sum(b for a, b in zip(e["test"], ye["test"]) if a), sum(e["test"])),
                           **({k: v for k, v in e["info"].items() if k not in ("val_acc_pct", "test_acc_pct", "test_macro_f1")} if "info" in e else {})}
    base = max(("majority", "keyword_rule", "final_mapped"), key=lambda n: E[n]["val_acc"])
    stud = max(("edits_text", "edits_ctx"), key=lambda n: E[n]["val_acc"])
    res["edits"] = edits_res
    res["size_task"] = size_res
    res["best_baseline_by_val"], res["best_student_by_val"] = base, stud
    res["mcnemar_best_student_vs_best_baseline"] = mcnemar(E[base]["okt"], E[stud]["okt"])
    res["mcnemar_vs_final_mapped"] = {n: mcnemar(E["final_mapped"]["okt"], E[n]["okt"]) for n in ("edits_text", "edits_ctx")}
    res["mcnemar_ctx_vs_text"] = mcnemar(E["edits_text"]["okt"], E["edits_ctx"]["okt"])
    # edits accuracy by stratum on test
    res["edits_test_by_stratum"] = {n: {s: f"{sum(E[n]['okt'][i] for i, x in enumerate(te) if x['stratum'] == s)}/{sum(x['stratum'] == s for x in te)}"
                                        for s in sorted({x["stratum"] for x in te})} for n in E}
    (R / "stage14.json").write_text(json.dumps(res, indent=1))
    show = {k: res[k] for k in ("labelled", "edits", "left_out", "diff_but_not_finished", "escalated", "prev_reply_found",
                                "best_baseline_by_val", "best_student_by_val", "mcnemar_best_student_vs_best_baseline",
                                "mcnemar_vs_final_mapped", "mcnemar_ctx_vs_text", "edits_test_by_stratum", "edits_yes_rate_by_stratum_train")}
    print(json.dumps(show, indent=1))
    print(json.dumps({n: {k: v for k, v in d.items() if k != "curve"} for n, d in edits_res.items()}, indent=1))
    print(json.dumps({n: {k: v for k, v in d.items() if k != "curve"} for n, d in size_res.items()}, indent=1))


if __name__ == "__main__":
    main()
