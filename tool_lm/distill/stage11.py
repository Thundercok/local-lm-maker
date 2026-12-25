"""Stage 11: is the stage-10 amplification robust, and how many human labels does the recipe need?

Fixed in advance (config.json is written before any scoring):
  replicate  arms hand90 + rewrites from each teacher run: stage-10 (verb prompt, seed 42), verb seed 7, verb seed 13,
             users prompt seed 42. Each paired (exact McNemar) against hand90 without rewrites on held-out v2 (200) and on
             the stage-10 strict subset (131 boundary items whose leading verb no stage-10 rewrite starts with).
             Also reported: the "union-strict" subset (no rewrite of ANY run starts with that verb) and one exploratory
             arm with all four rewrite sets pooled.
  budget     k in (15, 30, 45, 60, 90) human items from the 90-item boundary set, 3 draws (k = 90 is the whole set, 1 draw).
             Draws are stratified by kind and nested (k takes a prefix of one proportional order per draw).
             plain = base + k items; amplified = base + k items + the stage-10 (seed 42) rewrites of those same items.
             No new teacher calls. Question: smallest k whose amplified arm matches plain hand90 (74.00) on held-out v2;
             each draw paired against plain hand90.
Base = orig + paraphrases + pools (spec-v2 labels); wd picked on val. Held-out v2 has been scored in stages 9 and 10:
it is no longer a fresh test, only a fixed paired yardstick.

  python -m tool_lm.distill.stage11 replicate
  python -m tool_lm.distill.stage11 budget
  python -m tool_lm.distill.stage11 final --rewrites pooled4

final (step 3, written after replicate/budget, before any v3 scoring): held-out v3 (80 items, frozen, sha256 fa7ef30e...)
  arms      a0; hand90 (plain); hand90_para (stage-10 recipe, seed-42 rewrites); final = hand90 + 20 top-up named-file items
            + chosen rewrites of the 90 + teacher rewrites of the top-up. First scored on held-out v2 (a choice step,
            v2 is no longer fresh), then each arm scored ONCE on v3.
  primary   exact McNemar, final vs hand90 (plain), all 80 v3 items. Secondary: final vs hand90_para; v3 routine-file (16).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import time
from pathlib import Path

import torch

from tool_lm.distill.boundary_set import build as build_boundary
from tool_lm.distill.heldout2 import first_word
from tool_lm.distill.linear import LinearStudent, load_rows
from tool_lm.distill.stage3 import D, S1, strip
from tool_lm.distill.stage7 import S5, mcnemar
from tool_lm.distill.stage9 import HELD1, HELD1_SHA, HELD2, HELD2_SHA

R = Path("runs/distill_s11_replicate")
S10 = Path("runs/distill_s10_amplify")
PARA_RUNS = {"verb_s42": S10 / "hand_para.jsonl", "verb_s7": R / "para_verb_s7/hand_para.jsonl",
             "verb_s13": R / "para_verb_s13/hand_para.jsonl", "users_s42": R / "para_users_s42/hand_para.jsonl"}
KS = (15, 30, 45, 60, 90)
DRAWS = (0, 1, 2)


def base_rows() -> tuple[list[dict], list[dict]]:
    orig, val = strip(load_rows(D / "train.jsonl")), load_rows(D / "val.jsonl")
    return orig + strip(load_rows(S1 / "teacher/paraphrases.jsonl")) + strip(load_rows(S5 / "pools_v2.jsonl")), val


def tests() -> tuple[list[dict], list[dict]]:
    assert hashlib.sha256(HELD2.read_bytes()).hexdigest() == HELD2_SHA
    assert hashlib.sha256(HELD1.read_bytes()).hexdigest() == HELD1_SHA
    return load_rows(HELD2), load_rows(HELD1)


def stage10_strict(h2: list[dict]) -> list[int]:
    verbs = {first_word(r["input"]) for r in load_rows(S10 / "hand_para.jsonl")}
    return [i for i, r in enumerate(h2) if r["part"] == "boundary" and first_word(r["input"]) not in verbs]


def score(s: LinearStudent, h2: list[dict], h1: list[dict], subsets: dict[str, list[int]]) -> dict:
    pred = s.predict([r["input"] for r in h2])
    c = [int(p == r["target"]) for p, r in zip(pred, h2)]
    c1 = [int(p == r["target"]) for p, r in zip(s.predict([r["input"] for r in h1]), h1)]
    corr = {"heldout2": c, "heldout1": c1}
    for name, ix in subsets.items():
        corr[f"heldout2_{name}"] = [c[i] for i in ix]
    acc = {k: round(100 * sum(v) / max(len(v), 1), 2) for k, v in corr.items()}
    grp = collections.defaultdict(lambda: [0, 0])
    for x, r in zip(c, h2):
        grp[r["kind"]][0] += x
        grp[r["kind"]][1] += 1
    return {"wd": s.wd, "val_acc": round(100 * s.val_acc, 2), "acc": acc, "correct": corr,
            "by_kind": {k: f"{a}/{n}" for k, (a, n) in grp.items()},
            "errors": [{"input": r["input"], "gold": r["label"], "pred": p} for p, r, x in zip(pred, h2, c) if not x]}


def proportional_order(items: list[dict], seed: int) -> list[dict]:
    """Stratified nested order: within each kind a random permutation; item at position p of a kind of size n gets key
    (p + 0.5) / n, so any prefix holds kinds in proportion to their size (ties broken at random)."""
    rng = random.Random(seed)
    by = collections.defaultdict(list)
    for r in items:
        by[r["kind"]].append(r)
    keyed = []
    for kind in sorted(by):
        rs = by[kind][:]
        rng.shuffle(rs)
        keyed += [((p + 0.5) / len(rs), rng.random(), r) for p, r in enumerate(rs)]
    return [r for _, _, r in sorted(keyed, key=lambda t: (t[0], t[1]))]


def subsets_for(h2: list[dict]) -> dict[str, list[int]]:
    ix = {part: [i for i, r in enumerate(h2) if r["part"] == part] for part in ("boundary", "regression")}
    ix["strict"] = stage10_strict(h2)
    return ix


def replicate(threads: int) -> None:
    h2, h1 = tests()
    base, val = base_rows()
    hand = build_boundary()
    paras = {k: load_rows(p) for k, p in PARA_RUNS.items()}
    sub = subsets_for(h2)
    all_verbs = {first_word(r["input"]) for ps in paras.values() for r in ps}
    sub["union_strict"] = [i for i, r in enumerate(h2) if r["part"] == "boundary" and first_word(r["input"]) not in all_verbs]
    res: dict = {"n_para": {k: len(v) for k, v in paras.items()}, "n_strict": len(sub["strict"]),
                 "n_union_strict": len(sub["union_strict"]), "arms": {}}
    arms = [("hand90", hand)] + [(f"para_{k}", hand + v) for k, v in paras.items()]
    arms.append(("para_pooled4", hand + [r for v in paras.values() for r in v]))
    for name, extra in arms:
        t0 = time.time()
        s = LinearStudent().fit(base + strip(extra), val)
        out = score(s, h2, h1, sub) | {"n_extra": len(extra), "fit_seconds": round(time.time() - t0, 1)}
        res["arms"][name] = out
        print(name, out["acc"], flush=True)
    A = res["arms"]
    sets = ("heldout2", "heldout2_boundary", "heldout2_regression", "heldout2_strict", "heldout2_union_strict", "heldout1")
    res["mcnemar_vs_hand90"] = {n: {k: mcnemar(A["hand90"]["correct"][k], A[n]["correct"][k]) for k in sets}
                                for n in A if n != "hand90"}
    four = [f"para_{k}" for k in PARA_RUNS]
    res["summary_4_runs"] = {k: {"mean": round(sum(A[n]["acc"][k] for n in four) / 4, 2),
                                 "min": min(A[n]["acc"][k] for n in four), "max": max(A[n]["acc"][k] for n in four),
                                 "hand90": A["hand90"]["acc"][k]} for k in sets}
    (R / "stage11_replicate.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("summary_4_runs", "mcnemar_vs_hand90")}, indent=1))


def budget(threads: int) -> None:
    h2, h1 = tests()
    base, val = base_rows()
    hand = build_boundary()
    para = load_rows(S10 / "hand_para.jsonl")
    by_src = collections.defaultdict(list)
    for r in para:
        by_src[r["source"]].append(r)
    assert {r["input"] for r in hand} >= set(by_src)
    sub = subsets_for(h2)
    res: dict = {"ks": KS, "draws": DRAWS, "arms": {}}
    hand90_corr = None
    for d in DRAWS:
        order = proportional_order(hand, seed=d)
        for k in KS:
            if k == 90 and d > 0:
                continue  # the whole set: one draw
            pick = order[:k]
            amp = [r for x in pick for r in by_src[x["input"]]]
            for mode, extra in (("plain", pick), ("amp", pick + amp)):
                name = f"{mode}{k}_d{d}"
                s = LinearStudent().fit(base + strip(extra), val)
                out = score(s, h2, h1, sub) | {"k": k, "draw": d, "mode": mode, "n_human": k, "n_rewrites": len(extra) - k,
                                               "picked_kinds": dict(collections.Counter(x["kind"] for x in pick)),
                                               "picked": [x["input"] for x in pick]}
                res["arms"][name] = out
                if name == "plain90_d0":
                    hand90_corr = out["correct"]
                print(name, len(extra), out["acc"]["heldout2"], out["acc"]["heldout2_strict"], flush=True)
    assert hand90_corr is not None
    A = res["arms"]
    for n, a in A.items():
        a["mcnemar_vs_plain90"] = {k: mcnemar(hand90_corr[k], a["correct"][k]) for k in ("heldout2", "heldout2_strict")}
    curve = {}
    for mode in ("plain", "amp"):
        for k in KS:
            xs = [A[n]["acc"] for n in A if A[n]["mode"] == mode and A[n]["k"] == k]
            curve[f"{mode}{k}"] = {m: {"mean": round(sum(x[m] for x in xs) / len(xs), 2), "min": min(x[m] for x in xs),
                                       "max": max(x[m] for x in xs), "n_draws": len(xs)}
                                   for m in ("heldout2", "heldout2_strict", "heldout2_boundary", "heldout2_regression", "heldout1")}
    res["curve"] = curve
    (R / "stage11_budget.json").write_text(json.dumps(res, indent=1))
    plot(res)
    print(json.dumps({k: (v["heldout2"], v["heldout2_strict"]["mean"]) for k, v in curve.items()}, indent=1))


def plot(res: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for mode, color, lab in (("plain", "#7a7a7a", "human labels only"), ("amp", "#1f6fb2", "human labels + teacher rewrites")):
        xs, ys = [], []
        for n, a in res["arms"].items():
            if a["mode"] == mode:
                ax.scatter(a["k"], a["acc"]["heldout2"], color=color, alpha=0.35, s=18)
        for k in res["ks"]:
            xs.append(k)
            ys.append(res["curve"][f"{mode}{k}"]["heldout2"]["mean"])
        ax.plot(xs, ys, marker="o", color=color, label=lab)
    a0 = 66.50  # stage 9/10 a0, same base, deterministic fit
    ax.axhline(a0, color="#bbbbbb", ls=":", lw=1)
    ax.text(16, a0 + 0.4, "no human labels (66.5)", fontsize=8, color="#888888")
    ax.set_xlabel("human-labelled boundary items (k)")
    ax.set_ylabel("held-out v2 accuracy (%), n = 200")
    ax.set_xticks(res["ks"])
    ax.set_title("Label budget: dots = draws, line = mean of 3 draws", fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(R / "budget_curve.png", dpi=150)


HELD3 = R / "test_boundary_heldout3.frozen.jsonl"
HELD3_SHA = "fa7ef30e2b726d5412ce1f310c393b5329ff9682b6f8288f5621fcda21ba86f2"


def final(threads: int, rewrites: str) -> None:
    h2, h1 = tests()
    assert hashlib.sha256(HELD3.read_bytes()).hexdigest() == HELD3_SHA
    h3 = load_rows(HELD3)
    base, val = base_rows()
    hand, top = build_boundary(), load_rows(R / "topup.jsonl")
    top_para = load_rows(R / "topup_para/hand_para.jsonl")
    s42 = load_rows(PARA_RUNS["verb_s42"])
    chosen = s42 if rewrites == "s42" else [r for p in PARA_RUNS.values() for r in load_rows(p)]
    sub2 = subsets_for(h2)
    rw_verbs = {first_word(r["input"]) for r in chosen + top_para}
    sub3 = {part: [i for i, r in enumerate(h3) if r["part"] == part] for part in ("boundary", "regression")}
    sub3["routine_file"] = [i for i, r in enumerate(h3) if r["kind"] == "routine_file"]
    sub3["strict"] = [i for i, r in enumerate(h3) if r["part"] == "boundary" and first_word(r["input"]) not in rw_verbs]
    arms = {"a0": [], "hand90": hand, "hand90_para": hand + s42, "final": hand + top + chosen + top_para}
    res: dict = {"rewrites": rewrites, "n": {k: len(v) for k, v in arms.items()}, "n_human": {"a0": 0, "hand90": 90, "hand90_para": 90, "final": 110},
                 "v3_sha256": HELD3_SHA, "v3_strict_n": len(sub3["strict"]),
                 "v3_boundary_verbs_supplied_by_rewrites": sorted({first_word(r["input"]) for r in h3 if r["part"] == "boundary"} & rw_verbs),
                 "arms": {}}
    for name, extra in arms.items():
        t0 = time.time()
        st = LinearStudent().fit(base + strip(extra), val)
        fit_s = time.time() - t0
        out = {"v2": score(st, h2, h1, sub2)}
        pred = st.predict([r["input"] for r in h3])
        c3 = [int(p == r["target"]) for p, r in zip(pred, h3)]
        corr3 = {"heldout3": c3} | {f"heldout3_{k}": [c3[i] for i in ix] for k, ix in sub3.items()}
        grp = collections.defaultdict(lambda: [0, 0])
        for x, r in zip(c3, h3):
            grp[r["kind"]][0] += x
            grp[r["kind"]][1] += 1
        out["v3"] = {"acc": {k: round(100 * sum(v) / max(len(v), 1), 2) for k, v in corr3.items()}, "correct": corr3,
                     "by_kind": {k: f"{a}/{n}" for k, (a, n) in grp.items()},
                     "errors": [{"input": r["input"], "gold": r["label"], "pred": p} for p, r, x in zip(pred, h3, c3) if not x]}
        texts = [r["input"] for r in h3 + h2]
        st.predict(texts[:8])
        t0 = time.perf_counter()
        for _ in range(3):
            for t in texts:
                st.predict([t])
        out["latency_ms_per_request"] = round(1000 * (time.perf_counter() - t0) / (3 * len(texts)), 3)
        out["n_params"] = st.n_params()
        out["fit_seconds"] = round(fit_s, 1)
        res["arms"][name] = out
        print(name, "v2", out["v2"]["acc"]["heldout2"], "v3", out["v3"]["acc"], out["latency_ms_per_request"], "ms", flush=True)
    A = res["arms"]
    k3 = ("heldout3", "heldout3_boundary", "heldout3_regression", "heldout3_routine_file", "heldout3_strict")
    res["mcnemar_v3"] = {f"{b}_vs_{a}": {k: mcnemar(A[a]["v3"]["correct"][k], A[b]["v3"]["correct"][k]) for k in k3}
                         for a, b in (("hand90", "final"), ("hand90_para", "final"), ("a0", "final"), ("hand90", "hand90_para"), ("a0", "hand90"))}
    res["mcnemar_v2_final_vs_hand90_para"] = {k: mcnemar(A["hand90_para"]["v2"]["correct"][k], A["final"]["v2"]["correct"][k])
                                             for k in ("heldout2", "heldout2_boundary", "heldout2_strict")}
    res["v2_routine_file"] = {n: A[n]["v2"]["by_kind"]["routine_file"] for n in A}
    (R / "stage11_final.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("mcnemar_v3", "mcnemar_v2_final_vs_hand90_para", "v2_routine_file")}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("replicate", "budget", "final"))
    ap.add_argument("--rewrites", choices=("s42", "pooled4"), default="s42")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.what == "final":
        final(args.threads, args.rewrites)
    else:
        {"replicate": replicate, "budget": budget}[args.what](args.threads)


if __name__ == "__main__":
    main()
