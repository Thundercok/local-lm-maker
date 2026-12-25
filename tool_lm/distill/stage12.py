"""Stage 12: the students on the user's REAL RAT prompts, scored with automatic signals only (no human labels).

Private data: reads RAT's logs read-only; writes only under the git-ignored runs/distill_s12_real/; prints counts, never
prompt text. Test = the frozen 150 (stage12_sample.py, sha256 aa6d1c85...). Secondary = all 1,161 eligible prompts.

Fixed before scoring:
  students  a0 = base only (no human labels); final = stage-11 final recipe (base + 90 + 20 top-up + pooled4 rewrites +
            top-up rewrites). Same deterministic fits as stage 11; wd on val. Escalate threshold tau = 5th percentile of
            the student's max-prob on val (stage-8 rule); a prompt with max-prob < tau is escalated.
  outcome   weak labels from what RAT's agent actually did (sessions/*.jsonl `diff`, joined by prompt + nearest time):
            diff touches >= 1 file  -> repo work. Tier: cheap if 1 file and <= 10 changed lines; complex if >= 4 files or
            >= 100 changed lines; otherwise routine. Student scored on (a) repo: predicts route_cheap/routine/complex;
            (b) tier: predicts exactly that tier. No diff, failures (completed=False, reject_reason) and unmatched turns
            get no label; their counts are reported. RAT's own routing fields are not used as gold: route_agent and
            task_tier are RAT's router decisions (mostly quota-pinned), escalated is always False.
  slash     explicit commands from wakeup_input_history whose first token is one of the 30 spec commands: gold = that
            command (distinct inputs). Reported also without inputs that occur in train.
  teacher   Qwen3-8B-4bit, label.py prompt (spec.py spec_text() + 2 train examples per label), 5 samples per prompt at
            temperature 0.7 / top_p 0.95. Keep a prompt if >= 4 of 5 samples give the same parsed label; report agreement
            of each student with that majority (not accuracy), McNemar final vs a0, and disagreements by group.

  python -m tool_lm.distill.stage12 students
  python -m tool_lm.distill.stage12 teacher      # GPU, batch 8, saved after every batch, resumable
  python -m tool_lm.distill.stage12 analyze
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import time
from datetime import datetime
from pathlib import Path

import torch

from tool_lm.distill.boundary_set import build as build_boundary
from tool_lm.distill.linear import LinearStudent, load_rows
from tool_lm.distill.real_sample import MAX_GAP_S, key, norm
from tool_lm.distill.spec import COMMANDS, LABELS, label_to_target, target_to_label
from tool_lm.distill.stage7 import mcnemar
from tool_lm.distill.stage11 import PARA_RUNS, base_rows
from tool_lm.distill.stage11 import R as S11
from tool_lm.distill.stage3 import strip

R = Path("runs/distill_s12_real")
TEST = R / "real_test.frozen.jsonl"
TEST_SHA = "aa6d1c85b07aa354f6c44ac4a8d489587252fceb23553a6c723f0de172a52c16"
STATE = Path.home() / ".local/state/rat"
RAT_REPO = Path.home() / "Documents/Github/recursive-agentic-tasking-harness"
K_SAMPLES, TEMP, TOP_P = 5, 0.7, 0.95
REPO = ("route_cheap", "route_routine", "route_complex")


def grp(label: str | None) -> str:
    if label is None:
        return "unparsed"
    if label.startswith("/"):
        return "command"
    return label.split(":")[-1].replace("route_", "")


def load_test() -> list[dict]:
    assert hashlib.sha256(TEST.read_bytes()).hexdigest() == TEST_SHA
    return load_rows(TEST)


# ---------------------------------------------------------------- students
def students(threads: int) -> None:
    torch.set_num_threads(threads)
    base, val = base_rows()
    hand, top = build_boundary(), load_rows(S11 / "topup.jsonl")
    pooled = [r for p in PARA_RUNS.values() for r in load_rows(p)]
    arms = {"a0": [], "final": hand + top + pooled + load_rows(S11 / "topup_para/hand_para.jsonl")}
    info = {}
    for name, extra in arms.items():
        s = LinearStudent().fit(base + strip(extra), val)
        mp = s.proba([r["input"] for r in val]).max(1).values
        tau = float(torch.quantile(mp, 0.05))
        s.save(R / f"student_{name}.pt")
        info[name] = {"n_extra": len(extra), "wd": s.wd, "val_acc": round(100 * s.val_acc, 2), "tau": round(tau, 4), "n_params": s.n_params()}
        print(name, info[name], flush=True)
    (R / "students.json").write_text(json.dumps(info, indent=1))


def predict(name: str, texts: list[str]) -> tuple[list[str], list[float]]:
    s = LinearStudent.load(R / f"student_{name}.pt")
    p = s.proba(texts)
    mx, ix = p.max(1)
    return [target_to_label(s.labels[i]) for i in ix.tolist()], mx.tolist()


# ---------------------------------------------------------------- teacher
def teacher(batch: int, seed: int) -> None:
    import mlx.core as mx
    from mlx_lm import batch_generate
    from mlx_lm.sample_utils import make_sampler

    from tool_lm.distill.label import Labeler, parse_label

    import copy

    rows = load_test()
    out = R / "teacher_samples.jsonl"
    done = {(d["n"], d["sample"]) for d in load_rows(out)} if out.exists() else set()
    lab = Labeler("mlx-community/Qwen3-8B-4bit", Path("tool_lm/data/splits_v2/train.jsonl"), 2)
    sampler = make_sampler(temp=TEMP, top_p=TOP_P)
    t0, secs = time.time(), 0.0
    for k in range(K_SAMPLES):
        mx.random.seed(seed + k)
        todo = [r for r in rows if (r["n"], k) not in done]
        for i in range(0, len(todo), batch):
            chunk, tb = todo[i : i + batch], time.time()
            suffixes = [lab._encode(r["prompt"])[len(lab.prefix):] for r in chunk]
            caches = [copy.deepcopy(lab.cache) for _ in chunk]
            resp = batch_generate(lab.model, lab.tok, suffixes, prompt_caches=caches, max_tokens=16, sampler=sampler)
            with out.open("a") as f:
                for r, text in zip(chunk, resp.texts):
                    f.write(json.dumps({"n": r["n"], "sample": k, "label": parse_label(text), "raw": text[:60]}) + "\n")
            secs += time.time() - tb
            print(f"sample {k} [{i + len(chunk)}/{len(todo)}] {time.time() - t0:.0f}s", flush=True)
    stats = {"k": K_SAMPLES, "temp": TEMP, "top_p": TOP_P, "seed": seed, "batch": batch, "spec": "spec.py spec_text() (current)", "per_label": 2,
             "gpu_seconds_this_run": round(secs, 1)}
    (R / "teacher_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


# ---------------------------------------------------------------- outcomes
def ts(x: str) -> float:
    return datetime.fromisoformat(x).timestamp()


def diff_size(d: str) -> tuple[int, int]:
    files = len(set(re.findall(r"^diff --git a/(\S+)", d or "", re.M)))
    lines = sum(1 for x in (d or "").splitlines() if x[:1] in "+-" and not x.startswith(("+++", "---")))
    return files, lines


def outcome_index() -> dict[str, list[tuple[float, int, int]]]:
    idx: dict[str, list[tuple[float, int, int]]] = collections.defaultdict(list)
    for p in sorted((STATE / "sessions").glob("*/*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                t = ts(r["timestamp"])
            except (ValueError, KeyError, TypeError):
                continue
            f, n = diff_size(r.get("diff") or "")
            idx[key(r.get("prompt") or "")].append((t, f, n))
    return idx


def runlog() -> dict[str, dict]:
    out = {}
    for line in (STATE / "runlog.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("turn_id") and r.get("role", "primary") == "primary":
            out[r["turn_id"]] = r
    return out


def outcome(item: dict, idx: dict, rl: dict) -> dict:
    t = ts(item["timestamp"])
    near = [(abs(tt - t), f, n) for tt, f, n in idx.get(key(item["prompt"]), []) if abs(tt - t) <= MAX_GAP_S]
    r = rl.get(item["turn_id"], {})
    failed = r.get("completed") is False or bool(r.get("reject_reason"))
    if not near:
        return {"status": "unmatched", "failed": failed}
    _, f, n = min(near)
    if f == 0:
        return {"status": "no_diff", "failed": failed}
    tier = "route_cheap" if f == 1 and n <= 10 else "route_complex" if f >= 4 or n >= 100 else "route_routine"
    return {"status": "repo", "tier": tier, "files": f, "lines": n, "failed": failed}


def slash_inputs() -> list[str]:
    seen, out = set(), []
    for line in (STATE / "wakeup_input_history").read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("+/"):
            t = norm(line[1:])
            if t.split()[0] in COMMANDS and t not in seen:
                seen.add(t)
                out.append(t)
    return out


def pct(a: int, n: int) -> float | None:
    return round(100 * a / n, 2) if n else None


def score_outcomes(items: list[dict], outs: list[dict], preds: dict[str, list[str]]) -> dict:
    ix = [i for i, o in enumerate(outs) if o["status"] == "repo"]
    res: dict = {"n": len(items), "status": dict(collections.Counter(o["status"] for o in outs)),
                 "failed": sum(o["failed"] for o in outs), "n_labelled": len(ix),
                 "gold_tier": dict(collections.Counter(outs[i]["tier"] for i in ix)), "arms": {}}
    corr = {}
    for a, p in preds.items():
        repo = [int(p[i] in REPO) for i in ix]
        tier = [int(p[i] == outs[i]["tier"]) for i in ix]
        corr[a] = (repo, tier)
        by = collections.defaultdict(lambda: [0, 0, 0])
        for i, rr, tt in zip(ix, repo, tier):
            s = items[i]["stratum"]
            by[s][0] += rr
            by[s][1] += tt
            by[s][2] += 1
        res["arms"][a] = {"repo_pct": pct(sum(repo), len(ix)), "tier_pct": pct(sum(tier), len(ix)),
                          "pred_groups": dict(collections.Counter(grp(p[i]) for i in ix)),
                          "by_stratum": {s: {"n": n, "repo_pct": pct(r, n), "tier_pct": pct(t, n)} for s, (r, t, n) in by.items()}}
    if "a0" in corr and "final" in corr:
        res["mcnemar_final_vs_a0"] = {"repo": mcnemar(corr["a0"][0], corr["final"][0]), "tier": mcnemar(corr["a0"][1], corr["final"][1])}
    return res


def analyze() -> None:
    from tool_lm.distill.stage12_sample import collect

    test = load_test()
    info = json.loads((R / "students.json").read_text())
    texts = [r["prompt"] for r in test]
    pred, conf = {}, {}
    for a in ("a0", "final"):
        pred[a], conf[a] = predict(a, texts)
    idx, rl = outcome_index(), runlog()
    res: dict = {"test_sha256": TEST_SHA, "students": info,
                 "pred_groups_150": {a: dict(collections.Counter(grp(x) for x in pred[a])) for a in pred}}

    # 1. outcome labels: frozen 150 (primary) and every eligible prompt (secondary)
    outs = [outcome(r, idx, rl) for r in test]
    res["outcome_150"] = score_outcomes(test, outs, pred)
    _, cands, _, _ = collect(STATE, RAT_REPO)
    outs_all = [outcome(r, idx, rl) for r in cands]
    pall = {a: predict(a, [r["prompt"] for r in cands])[0] for a in ("a0", "final")}
    res["outcome_all"] = score_outcomes(cands, outs_all, pall)

    # explicit slash commands
    sl = slash_inputs()
    train_keys = {key(r["input"]) for r in load_rows(Path("tool_lm/data/splits_v2/train.jsonl"))}
    gold = [t.split()[0] for t in sl]
    novel = [i for i, t in enumerate(sl) if key(t) not in train_keys]
    res["slash"] = {"n_distinct": len(sl), "n_not_in_train": len(novel), "gold_commands": dict(collections.Counter(gold)), "arms": {}}
    sc = {}
    for a in ("a0", "final"):
        p = predict(a, sl)[0]
        c = [int(x == g) for x, g in zip(p, gold)]
        sc[a] = c
        res["slash"]["arms"][a] = {"acc_pct": pct(sum(c), len(c)), "acc_not_in_train_pct": pct(sum(c[i] for i in novel), len(novel)),
                                   "wrong_as": dict(collections.Counter(f"{g}->{x}" for x, g, ok in zip(p, gold, c) if not ok).most_common(10))}
    res["slash"]["mcnemar_final_vs_a0"] = mcnemar(sc["a0"], sc["final"])

    # 2. teacher self-consistency
    samples = collections.defaultdict(list)
    for d in load_rows(R / "teacher_samples.jsonl"):
        samples[d["n"]].append(d["label"])
    maj, kept = {}, []
    for i, r in enumerate(test):
        labs = samples[r["n"]]
        assert len(labs) == K_SAMPLES, (r["n"], len(labs))
        (top, c), = collections.Counter(labs).most_common(1)
        maj[i] = (top, c)
        if c >= 4 and top is not None:
            kept.append(i)
    agree = {a: [int(pred[a][i] == maj[i][0]) for i in kept] for a in pred}
    agree_g = {a: [int(grp(pred[a][i]) == grp(maj[i][0])) for i in kept] for a in pred}
    t = {"n_kept": len(kept), "kept_pct": pct(len(kept), len(test)),
         "consistency_hist": dict(collections.Counter(c for _, c in maj.values())),
         "unparsed_samples": sum(x is None for v in samples.values() for x in v),
         "teacher_majority_groups_kept": dict(collections.Counter(grp(maj[i][0]) for i in kept)),
         "kept_by_stratum": dict(collections.Counter(test[i]["stratum"] for i in kept)), "arms": {}}
    for a in pred:
        dis = collections.Counter(f"teacher {grp(maj[i][0])} / student {grp(pred[a][i])}" for i, ok in zip(kept, agree[a]) if not ok)
        by_g = collections.defaultdict(lambda: [0, 0])
        for i, ok in zip(kept, agree[a]):
            by_g[grp(maj[i][0])][0] += ok
            by_g[grp(maj[i][0])][1] += 1
        by_s = collections.defaultdict(lambda: [0, 0])
        for i, ok in zip(kept, agree[a]):
            by_s[test[i]["stratum"]][0] += ok
            by_s[test[i]["stratum"]][1] += 1
        t["arms"][a] = {"agree_pct": pct(sum(agree[a]), len(kept)), "agree_group_pct": pct(sum(agree_g[a]), len(kept)),
                        "agree_by_teacher_group": {g: f"{x}/{n}" for g, (x, n) in by_g.items()},
                        "agree_by_stratum": {s: f"{x}/{n}" for s, (x, n) in by_s.items()},
                        "disagreements": dict(dis.most_common(12))}
    t["mcnemar_final_vs_a0"] = {"label": mcnemar(agree["a0"], agree["final"]), "group": mcnemar(agree_g["a0"], agree_g["final"])}
    # teacher on the outcome-labelled part of the 150 (majority of 5, any consistency)
    oi = [i for i, o in enumerate(outs) if o["status"] == "repo"]
    t["teacher_on_outcome"] = {"n": len(oi), "repo_pct": pct(sum(maj[i][0] in REPO for i in oi), len(oi)),
                               "tier_pct": pct(sum(maj[i][0] == outs[i]["tier"] for i in oi), len(oi))}
    res["teacher_agreement"] = t

    # 3. escalate threshold (val-chosen tau)
    esc = {}
    for a in pred:
        tau = info[a]["tau"]
        cov = [i for i in range(len(test)) if conf[a][i] >= tau]
        ck = [i for i in kept if conf[a][i] >= tau]
        co = [i for i in oi if conf[a][i] >= tau]
        esc[a] = {"tau": tau, "coverage_pct": pct(len(cov), len(test)), "covered_n": len(cov),
                  "covered_by_stratum": dict(collections.Counter(test[i]["stratum"] for i in cov)),
                  "teacher_kept_covered": len(ck), "agree_on_covered_pct": pct(sum(pred[a][i] == maj[i][0] for i in ck), len(ck)),
                  "agree_on_escalated_pct": pct(sum(pred[a][i] == maj[i][0] for i in kept if conf[a][i] < tau), len(kept) - len(ck)),
                  "outcome_covered": len(co), "outcome_repo_on_covered_pct": pct(sum(pred[a][i] in REPO for i in co), len(co)),
                  "pred_groups_covered": dict(collections.Counter(grp(pred[a][i]) for i in cov))}
    res["escalate"] = esc
    (R / "stage12.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("outcome_150", "slash", "teacher_agreement", "escalate")}, indent=1)[:6000])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("students", "teacher", "analyze"))
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=12)
    args = ap.parse_args()
    if args.what == "students":
        students(args.threads)
    elif args.what == "teacher":
        teacher(args.batch, args.seed)
    else:
        analyze()


if __name__ == "__main__":
    main()
