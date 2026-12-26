"""Stage 13: train the student on REAL RAT traffic, labelled automatically (logged outcomes, then teacher votes).

Private data: reads RAT's logs read-only; writes only under the git-ignored runs/distill_s13_realtrain/; prints counts
only. No human labels of any kind.

Fixed before training (written with the split, before any teacher run or fit):
  items     every distinct typed prompt in routing.jsonl (stage-12 filters and redaction, real_v1 prompts included),
            plus prompts longer than RAT's 200-char snippet recovered in full from sessions/*.jsonl, plus distinct slash
            inputs from wakeup_input_history whose command is one of the spec's 30. Deduplicated on key(), first time wins.
  split     by time of first occurrence: oldest 70% train, next 10% val, newest 20% test. Stage-12 frozen prompts are
            dropped from train and val (kept if in test). Test sha256 frozen at split time.
  labels    outcome first: slash input -> its command; agent diff (stage-12 rule: 1 file & <=10 lines cheap, >=4 files or
            >=100 lines complex, else routine); RAT escalated the turn ("[Escalated from ...]" resend) -> at least
            route_routine. No outcome -> teacher (Qwen3-8B-4bit, label.py prompt, 5 samples, temp 0.7) majority if >=4/5.
            Else unlabelled (not used).
  offered   a reply that is word for word one of the options RAT just offered is handled by a rule (route as a
            continuation of the previous turn); kept out of student train/test, reported separately.
  arms      a0 (base), final (stage-11 recipe), real (real train only), real_syn (final's data + real train).
            wd picked on real val for real/real_syn, on synthetic val for a0/final (as before).
  tau       per arm on real val: the lowest max-prob threshold whose covered val items are >= 90% correct (ties: most
            coverage); none if no threshold reaches it.
  scoring   once on test (non-offered, labelled): exact accuracy (primary, McNemar vs final); repo recall and exact tier
            on outcome-labelled; slash accuracy; agreement with teacher-labelled; tau coverage and covered accuracy;
            full vs truncated text for prompts > 200 chars.

  python -m tool_lm.distill.stage13 split
  python -m tool_lm.distill.stage13 teacher        # GPU, resumable
  python -m tool_lm.distill.stage13 run
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from tool_lm.distill.boundary_set import build as build_boundary
from tool_lm.distill.linear import LinearStudent, load_rows
from tool_lm.distill.real_sample import MAX_GAP_S, SNIPPET_CHARS, _NOT_TYPED, find_previous, key, norm, previous_replies, was_offered
from tool_lm.distill.spec import COMMANDS, label_to_target, target_to_label
from tool_lm.distill.stage7 import mcnemar
from tool_lm.distill.stage11 import PARA_RUNS, base_rows
from tool_lm.distill.stage11 import R as S11
from tool_lm.distill.stage12 import REPO, STATE, RAT_REPO, diff_size, grp, pct, ts
from tool_lm.distill.stage12 import R as S12
from tool_lm.distill.stage12_sample import collect
from tool_lm.distill.stage3 import strip

R = Path("runs/distill_s13_realtrain")
K, TEMP, TOP_P, MIN_VOTES = 5, 0.7, 0.95, 4
TAU_TARGET = 0.90
TEACHER_CHARS = 2000  # one 5.6k-char prompt ran the GPU out of memory at batch 8; the teacher sees its first 2,000 chars


def tier_of(files: int, lines: int) -> str:
    return "route_cheap" if files == 1 and lines <= 10 else "route_complex" if files >= 4 or lines >= 100 else "route_routine"


# ---------------------------------------------------------------- split
def sessions_index() -> list[tuple[float, str, int, int]]:
    out = []
    for p in sorted((STATE / "sessions").glob("*/*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                t = ts(r["timestamp"])
            except (ValueError, KeyError, TypeError):
                continue
            f, n = diff_size(r.get("diff") or "")
            out.append((t, r.get("prompt") or "", f, n))
    return out


def split() -> None:
    import sys

    sys.path.insert(0, str(RAT_REPO))
    from rat.secret_guard import find_secrets, redact

    R.mkdir(parents=True, exist_ok=True)
    frozen = R / "test.frozen.jsonl"
    if frozen.exists():
        raise SystemExit(f"{frozen} exists: the split is frozen")
    rows, cands, why, n_red = collect(STATE, RAT_REPO, exclude_v1=False)
    sess = sessions_index()
    by_key = collections.defaultdict(list)
    for t, p, f, n in sess:
        by_key[key(p)].append((t, f, n))
    # escalations: RAT resent the prompt with its own note
    esc_keys = {key(r["prompt_snippet"]) for r in rows if "[Escalated from" in (r.get("prompt_snippet") or "")}
    items, seen = [], set()

    def outcome(k: str, t: float) -> dict:
        near = [(abs(tt - t), f, n) for tt, f, n in by_key.get(k, []) if abs(tt - t) <= MAX_GAP_S]
        if not near:
            return {"matched": False, "files": 0, "lines": 0}
        _, f, n = min(near)
        return {"matched": True, "files": f, "lines": n}

    for c in cands:
        k = key(c["prompt"])
        seen.add(k)
        o = outcome(k, ts(c["timestamp"]))
        items.append({"id": c["turn_id"], "t": c["timestamp"], "prompt": c["prompt"], "source": "routing", "truncated_text": None,
                      "stratum": c["stratum"], "escalated": k in esc_keys, **o})
    # prompts longer than the snippet: recover the full text from sessions (same start, nearest time)
    index = previous_replies(STATE / "sessions")
    n_long, n_long_found = 0, 0
    for r in rows:
        if r["prompt_chars"] <= SNIPPET_CHARS or not r["prompt_snippet"].strip() or _NOT_TYPED.search(r["prompt_snippet"]):
            continue
        n_long += 1
        sk, t = key(r["prompt_snippet"]), ts(r["timestamp"])
        best = None
        for tt, p, f, n in sess:
            if abs(tt - t) <= MAX_GAP_S and key(p).startswith(sk[:150]) and len(p) > SNIPPET_CHARS:
                if best is None or abs(tt - t) < best[0]:
                    best = (abs(tt - t), p, f, n)
        if best is None:
            continue
        full = norm(best[1])
        if _NOT_TYPED.search(full):
            continue
        k = key(full)
        if k in seen:
            continue
        seen.add(k)
        n_long_found += 1
        fs = find_secrets(full)
        full = redact(full, fs) if fs else full
        snip = norm(r["prompt_snippet"])
        snip = redact(snip, find_secrets(snip))
        prev = find_previous(r, index)
        items.append({"id": r["turn_id"], "t": r["timestamp"], "prompt": full, "source": "routing_long", "truncated_text": snip,
                      "stratum": "offered" if was_offered(full, prev or "") else "longfull", "escalated": sk in esc_keys,
                      "matched": True, "files": best[2], "lines": best[3]})
    # slash inputs typed into RAT (history), first time each distinct input was typed
    hist = (STATE / "wakeup_input_history").read_text(encoding="utf-8", errors="replace").splitlines()
    cur_t, n_slash_other = None, collections.Counter()
    for line in hist:
        if line.startswith("# "):
            cur_t = line[2:].strip()
            continue
        if not line.startswith("+/") or cur_t is None:
            continue
        text = norm(line[1:])
        cmd = text.split()[0]
        if cmd not in COMMANDS:
            n_slash_other[cmd] += 1
            continue
        k = key(text)
        if k in seen:
            continue
        seen.add(k)
        t_iso = datetime.fromisoformat(cur_t).astimezone().isoformat()
        items.append({"id": f"hist-{len(items)}", "t": t_iso, "prompt": text, "source": "history", "truncated_text": None,
                      "stratum": "slash", "escalated": False, "matched": False, "files": 0, "lines": 0})
    items.sort(key=lambda x: ts(x["t"]))
    n = len(items)
    a, b = int(0.7 * n), int(0.8 * n)
    s12 = {key(r["prompt"]) for r in load_rows(S12 / "real_test.frozen.jsonl")}
    parts = {"train": items[:a], "val": items[a:b], "test": items[b:]}
    dropped_s12 = {p: sum(key(x["prompt"]) in s12 for x in parts[p]) for p in ("train", "val")}
    for p in ("train", "val"):
        parts[p] = [x for x in parts[p] if key(x["prompt"]) not in s12]
    for p, xs in parts.items():
        for x in xs:
            x["split"] = p
    text = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in parts["test"])
    for p in ("train", "val"):
        (R / f"{p}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in parts[p]), encoding="utf-8")
    frozen.write_text(text, encoding="utf-8")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    (R / "test.sha256").write_text(sha + "\n")
    (R / "frozen_at.txt").write_text(datetime.now(timezone.utc).isoformat() + "\n")
    stats = {"items": n, "from_routing": sum(x["source"] == "routing" for x in items), "long_over_snippet_rows": n_long,
             "long_recovered_full": n_long_found, "from_history_slash": sum(x["source"] == "history" for x in items),
             "history_slash_not_in_spec": dict(n_slash_other.most_common(15)), "secret_redacted_routing": n_red,
             "split_sizes": {p: len(v) for p, v in parts.items()}, "split_bounds": {p: [v[0]["t"], v[-1]["t"]] for p, v in parts.items() if v},
             "stage12_dropped_from": dropped_s12, "stage12_in_test": sum(key(x["prompt"]) in s12 for x in parts["test"]),
             "strata": {p: dict(collections.Counter(x["stratum"] for x in v)) for p, v in parts.items()},
             "escalated": {p: sum(x["escalated"] for x in v) for p, v in parts.items()},
             "diff": {p: sum(x["files"] > 0 for x in v) for p, v in parts.items()}, "test_sha256": sha}
    (R / "split_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def load_split(p: str) -> list[dict]:
    if p == "test":
        sha = (R / "test.sha256").read_text().strip()
        assert hashlib.sha256((R / "test.frozen.jsonl").read_bytes()).hexdigest() == sha
        return load_rows(R / "test.frozen.jsonl")
    return load_rows(R / f"{p}.jsonl")


def outcome_label(x: dict) -> tuple[str | None, str]:
    if x["source"] == "history":
        return x["prompt"].split()[0], "slash"
    if x["files"] > 0:
        t = tier_of(x["files"], x["lines"])
        if x["escalated"] and t == "route_cheap":
            t = "route_routine"
        return t, "diff"
    if x["escalated"]:
        return "route_routine", "escalated"
    return None, "none"


# ---------------------------------------------------------------- teacher
def teacher(batch: int, seed: int) -> None:
    import copy

    import mlx.core as mx
    from mlx_lm import batch_generate
    from mlx_lm.sample_utils import make_sampler

    from tool_lm.distill.label import Labeler, parse_label

    rows = [x for p in ("train", "val", "test") for x in load_split(p) if x["stratum"] != "offered"]
    out = R / "teacher_samples.jsonl"
    done = {(d["id"], d["sample"]) for d in load_rows(out)} if out.exists() else set()
    lab = Labeler("mlx-community/Qwen3-8B-4bit", Path("tool_lm/data/splits_v2/train.jsonl"), 2)
    sampler = make_sampler(temp=TEMP, top_p=TOP_P)
    t0, secs = time.time(), 0.0
    for k in range(K):
        mx.random.seed(seed + k)
        todo = [r for r in rows if (r["id"], k) not in done]
        for i in range(0, len(todo), batch):
            chunk, tb = todo[i : i + batch], time.time()
            suffixes = [lab._encode(r["prompt"][:TEACHER_CHARS])[len(lab.prefix):] for r in chunk]
            caches = [copy.deepcopy(lab.cache) for _ in chunk]
            resp = batch_generate(lab.model, lab.tok, suffixes, prompt_caches=caches, max_tokens=16, sampler=sampler)
            with out.open("a") as f:
                for r, text in zip(chunk, resp.texts):
                    f.write(json.dumps({"id": r["id"], "sample": k, "label": parse_label(text)}) + "\n")
            secs += time.time() - tb
            print(f"sample {k} [{i + len(chunk)}/{len(todo)}] {time.time() - t0:.0f}s", flush=True)
    prev = json.loads((R / "teacher_stats.json").read_text()) if (R / "teacher_stats.json").exists() else {"gpu_seconds": 0}
    stats = {"k": K, "temp": TEMP, "top_p": TOP_P, "seed": seed, "batch": batch, "n_prompts": len(rows),
             "gpu_seconds": round(prev["gpu_seconds"] + secs, 1)}
    (R / "teacher_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


def teacher_votes() -> dict[str, tuple[str | None, int]]:
    s = collections.defaultdict(list)
    for d in load_rows(R / "teacher_samples.jsonl"):
        s[d["id"]].append(d["label"])
    out = {}
    for i, labs in s.items():
        assert len(labs) == K, (i, len(labs))
        (top, c), = collections.Counter(labs).most_common(1)
        out[i] = (top, c)
    return out


def labelled(xs: list[dict], votes: dict) -> list[dict]:
    """Non-offered items with a label; source is slash/diff/escalated/teacher."""
    out = []
    for x in xs:
        if x["stratum"] == "offered":
            continue
        lab, src = outcome_label(x)
        tv = votes.get(x["id"])
        if lab is None and tv and tv[0] is not None and tv[1] >= MIN_VOTES:
            lab, src = tv[0], "teacher"
        if lab is not None:
            out.append({**x, "label": lab, "label_source": src, "target": label_to_target(lab), "input": x["prompt"],
                        "teacher": tv[0] if tv and tv[1] >= MIN_VOTES else None})
    return out


# ---------------------------------------------------------------- train + score
def pick_tau(conf: list[float], ok: list[int]) -> float | None:
    best = None
    for tau in sorted(set(conf)):
        cov = [o for c, o in zip(conf, ok) if c >= tau]
        if cov and sum(cov) / len(cov) >= TAU_TARGET:
            if best is None or len(cov) > best[1]:
                best = (tau, len(cov))
    return best[0] if best else None


def run(threads: int) -> None:
    torch.set_num_threads(threads)
    votes = teacher_votes()
    tr, va, te = (labelled(load_split(p), votes) for p in ("train", "val", "test"))
    allx = {p: load_split(p) for p in ("train", "val", "test")}
    base, sval = base_rows()
    final_extra = build_boundary() + load_rows(S11 / "topup.jsonl") + [r for p in PARA_RUNS.values() for r in load_rows(p)] \
        + load_rows(S11 / "topup_para/hand_para.jsonl")
    real_tr = [{"input": x["input"], "target": x["target"]} for x in tr]
    real_va = [{"input": x["input"], "target": x["target"]} for x in va]
    arms = {"a0": (base, sval), "final": (base + strip(final_extra), sval), "real": (real_tr, real_va),
            "real_syn": (base + strip(final_extra) + real_tr, real_va)}
    res: dict = {"label_sources": {p: dict(collections.Counter(x["label_source"] for x in v)) for p, v in (("train", tr), ("val", va), ("test", te))},
                 "labelled": {"train": len(tr), "val": len(va), "test": len(te)},
                 "unlabelled_non_offered": {p: sum(x["stratum"] != "offered" for x in allx[p]) - n for p, n in (("train", len(tr)), ("val", len(va)), ("test", len(te)))},
                 "test_labels_by_group": dict(collections.Counter(grp(x["label"]) for x in te)), "arms": {}}
    # outcome vs teacher agreement (items with both)
    both = [x for x in tr + va + te if x["label_source"] in ("diff", "escalated", "slash") and x["teacher"]]
    res["outcome_vs_teacher"] = {"n": len(both), "exact_pct": pct(sum(x["label"] == x["teacher"] for x in both), len(both)),
                                 "repo_pct": pct(sum(x["teacher"] in REPO for x in both if x["label"] in REPO), sum(x["label"] in REPO for x in both)),
                                 "teacher_said": dict(collections.Counter(grp(x["teacher"]) for x in both if x["label"] in REPO))}
    # offered replies: what RAT did next
    off = [x for p in allx.values() for x in p if x["stratum"] == "offered"]
    res["offered"] = {"n": len(off), "share_of_items_pct": pct(len(off), sum(map(len, allx.values()))),
                      "diff_pct": pct(sum(x["files"] > 0 for x in off), len(off)), "escalated": sum(x["escalated"] for x in off),
                      "tier_when_diff": dict(collections.Counter(tier_of(x["files"], x["lines"]) for x in off if x["files"] > 0)),
                      "unmatched": sum(not x["matched"] for x in off)}
    correct = {}
    for name, (train, val) in arms.items():
        s = LinearStudent().fit(train, val)
        s.save(R / f"student_{name}.pt")
        pv = s.proba([x["input"] for x in va])
        cv, iv = pv.max(1)
        okv = [int(target_to_label(s.labels[i]) == x["label"]) for i, x in zip(iv.tolist(), va)]
        tau = pick_tau(cv.tolist(), okv)
        p = s.proba([x["input"] for x in te])
        conf, ix = p.max(1)
        pred = [target_to_label(s.labels[i]) for i in ix.tolist()]
        ok = [int(a == x["label"]) for a, x in zip(pred, te)]
        correct[name] = ok
        sub = lambda f: [i for i, x in enumerate(te) if f(x)]
        out_i, slash_i, t_i = sub(lambda x: x["label_source"] in ("diff", "escalated")), sub(lambda x: x["label_source"] == "slash"), \
            sub(lambda x: x["label_source"] == "teacher")
        cov = [i for i in range(len(te)) if tau is not None and conf[i] >= tau]
        by_g = collections.defaultdict(lambda: [0, 0])
        for x, o in zip(te, ok):
            by_g[grp(x["label"])][0] += o
            by_g[grp(x["label"])][1] += 1
        long_i = sub(lambda x: x["truncated_text"] is not None)
        trunc_ok = []
        if long_i:
            pt = s.proba([te[i]["truncated_text"] for i in long_i]).argmax(1).tolist()
            trunc_ok = [int(target_to_label(s.labels[j]) == te[i]["label"]) for j, i in zip(pt, long_i)]
        res["arms"][name] = {
            "n_train": len(train), "wd": s.wd, "val_acc_pct": round(100 * s.val_acc, 2), "real_val_acc_pct": pct(sum(okv), len(okv)),
            "test_exact_pct": pct(sum(ok), len(ok)),
            "outcome": {"n": len(out_i), "repo_recall_pct": pct(sum(pred[i] in REPO for i in out_i), len(out_i)),
                        "tier_pct": pct(sum(ok[i] for i in out_i), len(out_i))},
            "slash": {"n": len(slash_i), "acc_pct": pct(sum(ok[i] for i in slash_i), len(slash_i))},
            "teacher_agree": {"n": len(t_i), "pct": pct(sum(ok[i] for i in t_i), len(t_i))},
            "by_gold_group": {g: f"{a}/{n}" for g, (a, n) in sorted(by_g.items())},
            "tau": tau, "coverage_pct": pct(len(cov), len(te)), "covered_acc_pct": pct(sum(ok[i] for i in cov), len(cov)),
            "long_full_vs_truncated": {"n": len(long_i), "full_pct": pct(sum(ok[i] for i in long_i), len(long_i)),
                                       "truncated_pct": pct(sum(trunc_ok), len(trunc_ok))},
            "pred_groups": dict(collections.Counter(grp(x) for x in pred)), "n_params": s.n_params()}
        print(name, json.dumps({k: res["arms"][name][k] for k in ("test_exact_pct", "outcome", "slash", "teacher_agree", "tau", "coverage_pct", "covered_acc_pct")}), flush=True)
    res["mcnemar_vs_final"] = {a: mcnemar(correct["final"], correct[a]) for a in ("a0", "real", "real_syn")}
    res["mcnemar_real_syn_vs_real"] = mcnemar(correct["real"], correct["real_syn"])
    oi = [i for i, x in enumerate(te) if x["label_source"] in ("diff", "escalated")]
    res["mcnemar_outcome_subset_vs_final"] = {a: mcnemar([correct["final"][i] for i in oi], [correct[a][i] for i in oi]) for a in ("a0", "real", "real_syn")}
    (R / "stage13.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("label_sources", "labelled", "outcome_vs_teacher", "offered", "mcnemar_vs_final",
                                          "mcnemar_real_syn_vs_real", "mcnemar_outcome_subset_vs_final")}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("split", "teacher", "run"))
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    {"split": split, "teacher": lambda: teacher(args.batch, args.seed), "run": lambda: run(args.threads)}[args.what]()


if __name__ == "__main__":
    main()
