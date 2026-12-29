"""Stage 27 (task 2): make the fine-tuned (LoRA) student independent of a lucky seed. No stage 26 test item is scored again.

  python -m tool_lm.distill.stage27 dev        # clinc_dev.jsonl: CLINC items not in the stage 26 test, stage26.label rules
  python -m tool_lm.distill.stage27 prereg     # questions, arms, GO/ITERATE/KILL rules; written before the test file exists
  python -m tool_lm.distill.stage27 build      # clinc_test_v2.frozen.jsonl + sha256: cluster-disjoint from the stage 26 test and dev
  python -m tool_lm.distill.stage27 train      # extra LoRA seeds 3 and 4 (stage 26 config, epoch by val_hard)
  python -m tool_lm.distill.stage27 devscore   # every predictor on dev; picks the seed and the ensemble rule; writes choice.json
  python -m tool_lm.distill.stage27 score      # every predictor on the frozen test exactly once
  python -m tool_lm.distill.stage27 report     # report.json + RESULTS.md

Stage 26 found that the LoRA student's score on human text depends on the seed (label acc 90.2 / 84.7 / 78.2, driven by
out_of_scope 88 / 75 / 49), and that synthetic val_hard did not see it. Here the seed is chosen on human dev text (Q1), and three
seeds are combined (Q2). Gold labels are the stage 26 rule proxies; nothing is hand-labelled.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Callable

from tool_lm.distill import stage26 as S26

OUT = Path("runs/distill_s27_seeds")
DEV, PREREG, TEST, MAN, CHOICE = (OUT / "clinc_dev.jsonl", OUT / "prereg.json", OUT / "clinc_test_v2.frozen.jsonl",
                                  OUT / "manifest.json", OUT / "choice.json")
SEED = 27
NEW_SEEDS = (3, 4)
SEEDS = (42, 1, 2) + NEW_SEEDS
ENS = (42, 1, 2)  # the Q2 ensemble: the three stage 26 seeds, fixed before any dev score
N_TEST, N_DEV_OOS = 400, 150
TEST_PARTS = ("test", "oos_test")  # out_of_scope test items come only from CLINC's own test partitions
JACCARD = 0.5
BOOT = 10000
NON_OOS_MARGIN = 10.0  # GO also needs non-OOS accuracy no more than this many points below scratch_teacher (~34 items: a collapse guard)


def adapter(seed: int) -> Path:
    root = S26.OUT if seed in S26.SEEDS else OUT
    return root / "arms" / f"ft_teacher_s{seed}" / "best.safetensors"


# ---------------------------------------------------------------- dev / test split
def words(s: str) -> set[str]:
    return set(re.findall(r"\w+", s.lower()))


def clusters(items: list[dict]) -> list[list[int]]:
    """Near-duplicate groups: same kind and token Jaccard >= 0.5, single link (the stage 26 post-hoc rule)."""
    par = list(range(len(items)))

    def find(x: int) -> int:
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    by: dict[str, list[int]] = defaultdict(list)
    for i, z in enumerate(items):
        by[z["kind"]].append(i)
    w = [words(z["input"]) for z in items]
    for idx in by.values():
        for a, i in enumerate(idx):
            for j in idx[:a]:
                u = len(w[i] | w[j])
                if u and len(w[i] & w[j]) / u >= JACCARD:
                    par[find(i)] = find(j)
    g: dict[int, list[int]] = defaultdict(list)
    for i in range(len(items)):
        g[find(i)].append(i)
    return sorted(g.values(), key=lambda c: items[c[0]]["input"])


def split(by: dict[str, list[dict]], old: list[dict]) -> tuple[list[list[dict]], list[list[dict]]]:
    """(dev groups, test groups) of new items. A group touching an old (stage 26 test) item may only go to dev. Fresh non-OOS
    groups all go to test (CLINC has few left). Fresh out_of_scope groups go to test only if every member is in a test partition."""
    oldk = {r["input"].strip().lower() for r in old}
    items = [{**z, "_old": False} for k in sorted(by) for z in by[k] if z["input"].strip().lower() not in oldk]
    items += [{**r, "_old": True} for r in old]
    dev, test = [], []
    for ci, c in enumerate(clusters(items)):
        mem = [items[i] for i in c]
        new = [{k: v for k, v in m.items() if k != "_old"} | {"cluster": f"c{ci}"} for m in mem if not m["_old"]]
        if not new:
            continue
        if any(m["_old"] for m in mem):
            dev.append(new)
        elif mem[0]["kind"] != "out_of_scope" or all(m["partition"] in TEST_PARTS for m in mem):
            test.append(new)
        else:
            dev.append(new)
    return dev, test


def pick(groups: list[list[dict]], n_oos: int, seed: int) -> list[dict]:
    """Every non-OOS item, plus n_oos out_of_scope items, one per group: up to half from the named OOS intents, the rest CLINC's oos queries."""
    r = random.Random(seed)
    non = sorted((m for g in groups for m in g if m["kind"] != "out_of_scope"), key=lambda z: z["input"])
    first = []
    for g in sorted((g for g in groups if g[0]["kind"] == "out_of_scope"), key=lambda g: g[0]["input"]):
        g = sorted(g, key=lambda z: z["input"])
        first.append(r.choice(g))
    r.shuffle(first)
    a, b = [z for z in first if z["intent"] == "oos"], [z for z in first if z["intent"] != "oos"]
    nb = min(len(b), n_oos - n_oos // 2)  # the named OOS intents cluster heavily; any shortfall comes from CLINC's own oos queries
    oos = a[: n_oos - nb] + b[:nb]
    assert len(oos) == n_oos, f"only {len(oos)} out_of_scope groups for {n_oos}"
    out = non + oos
    r.shuffle(out)
    return out


def pools() -> tuple[list[list[dict]], list[list[dict]]]:
    return split(S26.candidates(json.loads(S26.RAW.read_text()), S26.seen_inputs()), S26.rows(S26.TEST))


def cmd_dev() -> None:
    from tool_lm.distill import stage16 as S16

    if DEV.exists():
        raise SystemExit(f"{DEV} exists; refusing to overwrite")
    dev_g, test_g = pools()
    dev = pick(dev_g, N_DEV_OOS, SEED)
    S16.write(DEV, dev)
    info = {"n": len(dev), "by_kind": dict(Counter(r["kind"] for r in dev)), "by_partition": dict(Counter(r["partition"] for r in dev)),
            "sha256": S16.sha(DEV), "seed": SEED, "rule": "CLINC items not in the stage 26 test; non-OOS items are near-duplicates "
            "of stage 26 test items (fresh ones are kept for the test); out_of_scope from clusters outside CLINC's test partitions",
            "test_side_available": {k: sum(len(g) for g in test_g if g[0]["kind"] == k) for k in S26.QUOTA}}
    (OUT / "dev_manifest.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


# ---------------------------------------------------------------- pre-registration and the frozen test
RULES = {
    "Q1": "S* = the ft_teacher seed with the highest dev label accuracy (ties: earlier in seeds). GO if S* beats scratch_teacher on "
          "test_v2 label accuracy with exact McNemar p < 0.05 AND cluster-bootstrap 95% CI lower bound > 0 AND S* non-OOS accuracy "
          f">= scratch_teacher non-OOS accuracy - {NON_OOS_MARGIN}; KILL if S* <= scratch_teacher on label accuracy; ITERATE otherwise.",
    "Q2": "E = ensemble of seeds 42, 1, 2 with the rule chosen on dev. GO if E passes the same three tests as Q1 against scratch_teacher "
          "AND every one of the C(5,3) = 10 three-seed ensembles (same rule) is above scratch_teacher on label accuracy (no lucky "
          "draw needed); KILL if E <= scratch_teacher on label accuracy; ITERATE otherwise.",
}


def cmd_prereg() -> None:
    from tool_lm.distill import stage16 as S16

    if PREREG.exists() or TEST.exists():
        raise SystemExit("prereg/test already exist; refusing to overwrite")
    assert DEV.exists(), "build dev first"
    PREREG.write_text(json.dumps({
        "questions": {"Q1": "Does choosing the LoRA seed on human-written dev text (instead of synthetic val_hard) pick a seed that "
                            "beats scratch_teacher on a fresh human-written test?",
                      "Q2": "Does a 3-seed LoRA ensemble remove the dependence on a lucky seed (out_of_scope swing) and beat scratch_teacher?"},
        "test": f"clinc_test_v2: {N_TEST} CLINC150 requests labelled by stage26.label; every fresh non-OOS item (CLINC has few left) "
                f"plus out_of_scope items from CLINC's {TEST_PARTS} partitions, one per near-duplicate cluster, up to half from the named OOS "
                f"intents and the rest CLINC's `oos` queries; no item "
                f"in the same cluster (same kind, token Jaccard >= {JACCARD}, single link) as any stage 26 test or dev item; exact repeats "
                "of any training, teacher or validation input removed; frozen with sha256 before any model sees it. Known from counts before "
                "this file: about 34 non-OOS items in 5 kinds and about 366 out_of_scope, so the test is mostly out_of_scope",
        "dev": {"file": str(DEV), "sha256": S16.sha(DEV), "use": "seed choice (Q1) and ensemble rule (Q2) only"},
        "primary_metric": "label accuracy (tool name or abstain reason equals the rule label), raw greedy output, no constrained decoding",
        "arms": {"ft_teacher_s{42,1,2}": "stage 26 adapters, unchanged", "ft_teacher_s{3,4}": "new seeds, stage 26 config and data, epoch by val_hard",
                 "S*": "dev-chosen seed (Q1)", "valhard_pick": "seed with the best val_hard exact (the stage 26 rule), for comparison",
                 "E": "ensemble of seeds 42, 1, 2 (Q2); rule = avg_prob (next-token probabilities averaged over the 3 models, greedy, "
                      "unconstrained) or vote (majority of the 3 greedy labels; no majority -> S*'s output among them, else the dev-best "
                      "of the 3); the rule with higher dev label accuracy wins, vote on ties",
                 "scratch_teacher": "stage 22 masked n=2670, 3-seed avg_prob ensemble (same rows as ft_teacher)",
                 "scratch_base": "stage 19 n=0, 3-seed avg_prob ensemble"},
        "config": S26.CFG, "seeds": SEEDS, "ensemble_seeds": ENS, "rules": RULES,
        "secondary": "Spearman of dev vs test and val_hard vs test over the 5 seeds; regret (best test seed - S*); sd and min of out_of_scope "
                     "accuracy over 5 single seeds vs over the 10 three-seed ensembles; per-group accuracy (tool, missing, out_of_scope); "
                     "E vs S*; vs scratch_base; train minutes, MB on disk, ms per request",
        "scoring_once": "each predictor scored on the frozen test once; predictions saved; a rerun refuses to overwrite",
        "amendment": "first prereg (same minute, before the test file existed) said 'half oos intent'; the test partitions have only 98 "
                     "one-per-cluster groups from the named OOS intents, so the rest comes from CLINC's oos queries. No model output seen.",
        "git": S16.git_hash(), "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2))
    print("prereg written")


def cmd_build() -> None:
    from tool_lm.distill import stage16 as S16

    if TEST.exists():
        raise SystemExit(f"{TEST} is frozen; refusing to overwrite")
    assert PREREG.exists(), "write prereg first"
    dev = S26.rows(DEV)
    _, test_g = pools()
    n_non = sum(1 for g in test_g for m in g if m["kind"] != "out_of_scope")
    test = pick(test_g, N_TEST - n_non, SEED + 1)
    assert not {r["cluster"] for r in test} & {r["cluster"] for r in dev}
    assert not {r["input"].lower() for r in test} & {r["input"].lower() for r in dev + S26.rows(S26.TEST)}
    S16.write(TEST, test)
    man = {"n": len(test), "by_kind": dict(Counter(r["kind"] for r in test)), "by_partition": dict(Counter(r["partition"] for r in test)),
           "clusters": len({r["cluster"] for r in test}), "seed": SEED + 1, "test_sha256": S16.sha(TEST), "prereg_sha256": S16.sha(PREREG),
           "dev_sha256": S16.sha(DEV), "raw_sha256": S16.sha(S26.RAW), "source": S26.SOURCE, "license": "CC BY 3.0",
           "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    MAN.write_text(json.dumps(man, indent=2))
    print(json.dumps(man, indent=2))


def check() -> None:
    from tool_lm.distill import stage16 as S16

    m = json.loads(MAN.read_text())
    assert S16.sha(TEST) == m["test_sha256"] and S16.sha(PREREG) == m["prereg_sha256"] and S16.sha(DEV) == m["dev_sha256"], "files changed"


# ---------------------------------------------------------------- training and predictors
def cmd_train() -> None:
    from tool_lm.distill import stage18 as S18

    vh = S26.rows(S18.VH)
    for seed in NEW_SEEDS:
        d = OUT / "arms" / f"ft_teacher_s{seed}"
        if (d / "result.json").exists():
            continue
        res = S26.Small(seed).fit(S26.train_rows(S26.N_TEACHER), vh, d, S26.CFG["epochs"])
        (d / "result.json").write_text(json.dumps({"arm": "ft_teacher", "seed": seed, **res}, indent=2))
        gc.collect()


class AvgProb:
    """Several LoRA students decode together: at each step the next-token probabilities are averaged, then greedy. Unconstrained."""

    def __init__(self, seeds: tuple[int, ...]) -> None:
        self.ms = [S26.Small(s, adapter(s)) for s in seeds]
        self.mx = self.ms[0].mx
        self.eos = set(self.ms[0].tok.eos_token_ids) | set(self.ms[0].tok.encode("<|im_end|>", add_special_tokens=False))

    def one(self, text: str, max_tokens: int = 80) -> str:
        from mlx_lm.models.cache import make_prompt_cache

        mx, tok = self.mx, self.ms[0].tok
        caches = [make_prompt_cache(m.model) for m in self.ms]
        x, ids = mx.array([self.ms[0].prompt(text)]), []
        for _ in range(max_tokens):
            p = sum(mx.softmax(m.model(x, cache=c)[:, -1, :].astype(mx.float32), axis=-1) for m, c in zip(self.ms, caches))
            t = int(mx.argmax(p, axis=-1).item())
            if t in self.eos:
                break
            ids.append(t)
            s = tok.decode(ids)
            if "\n" in s.strip():
                break
            x = mx.array([[t]])
        return (tok.decode(ids).strip().splitlines() or [""])[0].strip()

    def predict(self, texts: list[str]) -> list[str]:
        out = [self.one(t) for t in texts]
        self.mx.clear_cache()
        return out


def label_vote(labels: list[str | None], order: list[int]) -> int:
    """Index of the output to keep: majority label wins (best-ranked member with it); no majority -> order[0]."""
    c = Counter(l for l in labels if l is not None).most_common()
    if c and c[0][1] > 1 and (len(c) == 1 or c[1][1] < c[0][1]):
        return min((order.index(i), i) for i, l in enumerate(labels) if l == c[0][0])[1]
    return order[0]


def scratch(prefix: str) -> Callable[[list[str]], list[str]]:
    from tool_lm.distill import stage20 as E

    models = [E.load(Path(f"{prefix}_s{s}") / "best.pt") for s in S26.SEEDS]
    ens = E.Ensemble(models, [0.0] * len(models))
    return lambda xs: ens.predict(xs, "avg_prob")


def run_all(items: list[dict], pd: Path, jobs: dict[str, Callable[[], Callable]], lat_file: Path | None) -> None:
    """Predict once per job; saved predictions are never overwritten. scratch (torch) jobs first, then MLX, one at a time."""
    from tool_lm.distill import stage16 as S16
    from tool_lm.distill import stage18 as S18

    texts = [r["input"] for r in items]
    lat = json.loads(lat_file.read_text()) if lat_file and lat_file.exists() else {}
    for name, make in jobs.items():
        p = pd / f"{name}.jsonl"
        if p.exists():
            continue
        predict = make()
        t0 = time.time()
        preds = predict(texts)
        batch_ms = 1000 * (time.time() - t0) / len(texts)
        S16.write(p, [{**r, "pred": x} for r, x in zip(items, preds)])
        if lat_file:
            one = []
            for r in S26.rows(S18.VH)[:20]:
                t1 = time.time()
                predict([r["input"]])
                one.append(1000 * (time.time() - t1))
            lat[name] = {"ms_single_median": round(sorted(one)[len(one) // 2], 2), "ms_per_item_batched": round(batch_ms, 2)}
            lat_file.write_text(json.dumps(lat, indent=2))
        print("scored", name, p, round(batch_ms, 1), "ms/item", flush=True)
        del predict
        gc.collect()


def single(seed: int) -> Callable[[], Callable]:
    return lambda: S26.Small(seed, adapter(seed)).predict


def correct(p: Path, items: list[dict]) -> tuple[list[bool], list[str | None]]:
    pr = S26.rows(p)
    assert [x["input"] for x in pr] == [r["input"] for r in items], p
    labs = [S26.pred_label(x["pred"]) for x in pr]
    return [l == r["label"] for l, r in zip(labs, items)], labs


def acc(ok: list[bool]) -> float:
    return round(100 * mean(ok), 2) if ok else float("nan")


def cmd_devscore() -> None:
    check()
    dev = S26.rows(DEV)
    pd = OUT / "preds_dev"
    jobs: dict[str, Callable[[], Callable]] = {k: (lambda v=v: scratch(v)) for k, v in S26.SCRATCH.items()}
    jobs |= {f"ft_teacher_s{s}": single(s) for s in SEEDS}
    jobs["ens_avg_42_1_2"] = lambda: AvgProb(ENS).predict
    run_all(dev, pd, jobs, None)
    if CHOICE.exists():
        print(CHOICE.read_text())
        return
    res = {k: correct(pd / f"{k}.jsonl", dev) for k in jobs}
    seed_acc = {s: acc(res[f"ft_teacher_s{s}"][0]) for s in SEEDS}
    best = max(SEEDS, key=lambda s: (seed_acc[s], -SEEDS.index(s)))
    order = sorted(range(len(ENS)), key=lambda i: (ENS[i] != best, -seed_acc[ENS[i]], i))
    vote_ok = [lab == r["label"] for lab, r in zip(vote_labels([res[f"ft_teacher_s{s}"][1] for s in ENS], order), dev)]
    rule_acc = {"avg_prob": acc(res["ens_avg_42_1_2"][0]), "vote": acc(vote_ok)}
    rule = "avg_prob" if rule_acc["avg_prob"] > rule_acc["vote"] else "vote"
    ch = {"seed": best, "dev_acc": seed_acc, "rule": rule, "rule_dev_acc": rule_acc,
          "dev_acc_other": {k: acc(res[k][0]) for k in S26.SCRATCH}, "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    CHOICE.write_text(json.dumps(ch, indent=2))
    print(json.dumps(ch, indent=2))


def vote_labels(per_model: list[list[str | None]], order: list[int]) -> list[str | None]:
    return [col[label_vote(list(col), order)] for col in zip(*per_model)]


def combos() -> list[tuple[int, ...]]:
    return list(itertools.combinations(SEEDS, 3))


def ens_name(c: tuple[int, ...], rule: str) -> str:
    return f"ens_{'avg' if rule == 'avg_prob' else 'vote'}_" + "_".join(map(str, c))


def cmd_score() -> None:
    check()
    assert CHOICE.exists(), "run devscore first"
    ch = json.loads(CHOICE.read_text())
    test = S26.rows(TEST)
    jobs: dict[str, Callable[[], Callable]] = {k: (lambda v=v: scratch(v)) for k, v in S26.SCRATCH.items()}
    jobs |= {f"ft_teacher_s{s}": single(s) for s in SEEDS}
    if ch["rule"] == "avg_prob":
        jobs |= {ens_name(c, "avg_prob"): (lambda c=c: AvgProb(c).predict) for c in [ENS] + [c for c in combos() if c != ENS]}
    run_all(test, OUT / "preds", jobs, OUT / "latency.json")


# ---------------------------------------------------------------- report
def group(kind: str) -> str:
    return "out_of_scope" if kind == "out_of_scope" else "tool" if kind in S26.TOOL_KINDS else "missing"


def cluster_ci(a: list[bool], b: list[bool], cl: list[str], seed: int = SEED, n: int = BOOT) -> list[float]:
    """95% CI of acc(b) - acc(a) in points, resampling near-duplicate clusters."""
    by: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(cl):
        by[c].append(i)
    gs, r, d = list(by.values()), random.Random(seed), []
    for _ in range(n):
        s = [i for g in r.choices(gs, k=len(gs)) for i in g]
        d.append(100 * sum(int(b[i]) - int(a[i]) for i in s) / len(s))
    d.sort()
    return [round(d[int(0.025 * n)], 2), round(d[int(0.975 * n) - 1], 2)]


def verdict(acc_x: float, acc_base: float, p: float, ci_lo: float, non_x: float, non_base: float, extra: bool = True) -> str:
    if acc_x <= acc_base:
        return "KILL"
    if p < 0.05 and ci_lo > 0 and non_x >= non_base - NON_OOS_MARGIN and extra:
        return "GO"
    return "ITERATE"


def spearman(x: list[float], y: list[float]) -> float:
    def rank(v: list[float]) -> list[float]:
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2
            i = j + 1
        return r

    a, b = rank(x), rank(y)
    ma, mb = mean(a), mean(b)
    num = sum((p - ma) * (q - mb) for p, q in zip(a, b))
    den = (sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b)) ** 0.5
    return round(num / den, 3) if den else float("nan")


def model_mb() -> float:
    from huggingface_hub import try_to_load_from_cache

    d = Path(try_to_load_from_cache(S26.SMALL, "config.json")).parent
    return round(sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 2**20, 1)


def cmd_report() -> None:
    from tool_lm.distill import stage16 as S16

    check()
    ch = json.loads(CHOICE.read_text())
    test = S26.rows(TEST)
    G = [group(r["kind"]) for r in test]
    cl = [r["cluster"] for r in test]
    ok: dict[str, list[bool]] = {}
    labs: dict[str, list[str | None]] = {}
    for p in sorted((OUT / "preds").glob("*.jsonl")):
        ok[p.stem], labs[p.stem] = correct(p, test)
    seed_acc = ch["dev_acc"]
    if ch["rule"] == "vote":
        for c in combos():
            order = sorted(range(3), key=lambda i: (c[i] != ch["seed"], -seed_acc[str(c[i])], i))
            vl = vote_labels([labs[f"ft_teacher_s{s}"] for s in c], order)
            labs[ens_name(c, "vote")], ok[ens_name(c, "vote")] = vl, [l == r["label"] for l, r in zip(vl, test)]
    lat = json.loads((OUT / "latency.json").read_text())

    def stats(k: str) -> dict[str, Any]:
        g = {x: acc([o for o, y in zip(ok[k], G) if y == x]) for x in ("tool", "missing", "out_of_scope")}
        return {"label_acc": acc(ok[k]), "non_oos": acc([o for o, y in zip(ok[k], G) if y != "out_of_scope"]), **g,
                "balanced": round(mean(g.values()), 2), "parsed": acc([l is not None for l in labs[k]]), "latency": lat.get(k)}

    P = {k: stats(k) for k in ok}
    S, E0 = f"ft_teacher_s{ch['seed']}", ens_name(ENS, ch["rule"])
    vh = {s: json.loads((adapter(s).parent / "result.json").read_text()) for s in SEEDS}
    vh_pick = max(SEEDS, key=lambda s: (vh[s]["val_hard_exact"], -SEEDS.index(s)))

    def cmp(x: str, base: str) -> dict[str, Any]:
        return {**S16.mcnemar(ok[base], ok[x]), "diff": round(P[x]["label_acc"] - P[base]["label_acc"], 2),
                "cluster_ci95": cluster_ci(ok[base], ok[x], cl)}

    st = "scratch_teacher"
    tests = {f"{a} vs {b}": cmp(a, b) for a, b in [(S, st), (E0, st), (S, "scratch_base"), (E0, "scratch_base"), (E0, S),
                                                    (f"ft_teacher_s{vh_pick}", st)] + [(f"ft_teacher_s{s}", st) for s in SEEDS]}
    ens_all = {ens_name(c, ch["rule"]): P[ens_name(c, ch["rule"])] for c in combos()}
    q1 = verdict(P[S]["label_acc"], P[st]["label_acc"], tests[f"{S} vs {st}"]["p"], tests[f"{S} vs {st}"]["cluster_ci95"][0],
                 P[S]["non_oos"], P[st]["non_oos"])
    all_above = all(v["label_acc"] > P[st]["label_acc"] for v in ens_all.values())
    q2 = verdict(P[E0]["label_acc"], P[st]["label_acc"], tests[f"{E0} vs {st}"]["p"], tests[f"{E0} vs {st}"]["cluster_ci95"][0],
                 P[E0]["non_oos"], P[st]["non_oos"], all_above)
    single_oos = [P[f"ft_teacher_s{s}"]["out_of_scope"] for s in SEEDS]
    ens_oos = [v["out_of_scope"] for v in ens_all.values()]
    test_acc = [P[f"ft_teacher_s{s}"]["label_acc"] for s in SEEDS]
    mb = model_mb()
    rep = {"n": len(test), "groups": dict(Counter(G)), "manifest": json.loads(MAN.read_text()), "choice": ch, "predictors": P,
           "tests": tests, "verdict": {"Q1": q1, "Q2": q2}, "rules": RULES,
           "seeds": {"dev_acc": [seed_acc[str(s)] for s in SEEDS], "val_hard_exact": [vh[s]["val_hard_exact"] for s in SEEDS],
                     "test_acc": test_acc, "test_oos": single_oos, "seeds": SEEDS, "valhard_pick": vh_pick, "dev_pick": ch["seed"],
                     "spearman_dev_test": spearman([seed_acc[str(s)] for s in SEEDS], test_acc),
                     "spearman_valhard_test": spearman([vh[s]["val_hard_exact"] for s in SEEDS], test_acc),
                     "regret_dev_pick": round(max(test_acc) - P[S]["label_acc"], 2),
                     "fit_min": [round(vh[s]["fit_s"] / 60, 1) for s in SEEDS]},
           "variance": {"single_oos_sd": round(stdev(single_oos), 2), "single_oos_min": min(single_oos),
                        "ens_oos_sd": round(stdev(ens_oos), 2), "ens_oos_min": min(ens_oos),
                        "single_acc_sd": round(stdev(test_acc), 2), "single_acc_min": min(test_acc),
                        "ens_acc_sd": round(stdev(v["label_acc"] for v in ens_all.values()), 2),
                        "ens_acc_min": min(v["label_acc"] for v in ens_all.values()), "all_ensembles_above_scratch_teacher": all_above},
           "cost": {"base_model_mb": mb, "adapter_mb": round(adapter(42).stat().st_size / 2**20, 1),
                    "single_mb": round(mb + adapter(42).stat().st_size / 2**20, 1),
                    "ensemble_mb": round(mb + 3 * adapter(42).stat().st_size / 2**20, 1),
                    "train_min_per_seed_mean": round(mean(vh[s]["fit_s"] for s in SEEDS) / 60, 1)}}
    (OUT / "report.json").write_text(json.dumps(rep, indent=2))
    write_results(rep, S, E0)


def write_results(rep: dict[str, Any], S: str, E0: str) -> None:
    P, sd, v = rep["predictors"], rep["seeds"], rep["variance"]
    m = rep["manifest"]
    show = [S, E0, "scratch_teacher", "scratch_base"] + [f"ft_teacher_s{s}" for s in SEEDS if f"ft_teacher_s{s}" != S]
    L = ["# Stage 27: LoRA student without a lucky seed (dev-chosen seed, 3-seed ensemble), fresh CLINC150 test", "",
         "Auto-written by `python -m tool_lm.distill.stage27 report`. Gold labels are the stage 26 rule proxies over CLINC150 intents.", "",
         f"- Test v2: {rep['n']} requests, groups {rep['groups']}, {m['clusters']} near-duplicate clusters, sha256 `{m['test_sha256']}`.",
         f"- Kinds: {m['by_kind']}.",
         f"- Dev choice (`choice.json`, written before the test was scored): seed **{rep['choice']['seed']}**, ensemble rule **{rep['choice']['rule']}** "
         f"(dev label acc {rep['choice']['rule_dev_acc']}).",
         f"- **Q1 (dev-chosen seed beats scratch_teacher): {rep['verdict']['Q1']}**",
         f"- **Q2 (3-seed ensemble beats scratch_teacher, and every 3-of-5 ensemble does): {rep['verdict']['Q2']}**", "",
         "| Predictor | Label acc | Tool | Missing | Out of scope | Non-OOS | Balanced | Parsed | ms/request |", "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {k} | {P[k]['label_acc']} | {P[k]['tool']} | {P[k]['missing']} | {P[k]['out_of_scope']} | {P[k]['non_oos']} | {P[k]['balanced']} | "
          f"{P[k]['parsed']} | {(P[k]['latency'] or {}).get('ms_single_median', 'not measured (runs 3 models)')} |" for k in show]
    L += ["", "## Seeds (dev = human-text dev set, val_hard = synthetic)", "", "| Seed | Dev acc | val_hard exact | Test acc | Test OOS | Train min |", "|---|---|---|---|---|---|"]
    L += [f"| {s} | {sd['dev_acc'][i]} | {sd['val_hard_exact'][i]} | {sd['test_acc'][i]} | {sd['test_oos'][i]} | {sd['fit_min'][i]} |" for i, s in enumerate(sd["seeds"])]
    L += ["", f"- Dev pick: seed {sd['dev_pick']}; val_hard pick: seed {sd['valhard_pick']}; regret of dev pick: {sd['regret_dev_pick']} points.",
          f"- Spearman over 5 seeds: dev vs test {sd['spearman_dev_test']}; val_hard vs test {sd['spearman_valhard_test']}.", "",
          "## Spread: 5 single seeds vs the 10 three-seed ensembles", "",
          f"- Out-of-scope acc: single sd {v['single_oos_sd']}, min {v['single_oos_min']}; ensembles sd {v['ens_oos_sd']}, min {v['ens_oos_min']}.",
          f"- Label acc: single sd {v['single_acc_sd']}, min {v['single_acc_min']}; ensembles sd {v['ens_acc_sd']}, min {v['ens_acc_min']}.",
          "- The 10 ensembles share seeds, so their spread is not independent; the minimum is the practical number.", "",
          "| Ensemble | Label acc | Out of scope | Non-OOS |", "|---|---|---|---|"]
    L += [f"| {k} | {x['label_acc']} | {x['out_of_scope']} | {x['non_oos']} |" for k, x in P.items() if k.startswith("ens_")]
    L += ["", "## Tests (McNemar fixed/broken for the first arm; 95% cluster bootstrap CI of the difference)"]
    L += [f"- {k}: {x}" for k, x in rep["tests"].items()]
    L += ["", f"## Cost", f"- {rep['cost']}", "", "## Rules (from `prereg.json`)"] + [f"- {k}: {x}" for k, x in rep["rules"].items()]
    L += ["", "## Caveats",
          "- CLINC has few non-OOS requests left after the stage 26 test: the test is mostly out_of_scope, and 6 of 11 kinds are absent. "
          "Tool-call accuracy is barely measured here.",
          "- Dev non-OOS items are near-duplicates of stage 26 test items (allowed for dev, never for the test).",
          "- Label level only; rule-proxy gold; one pretrained model, one LoRA config.",
          "- Post hoc (`posthoc.txt`): the out_of_scope part of dev alone (fresh clusters, not near the stage 26 test) ranks the 5 seeds "
          "the same way as the test (Spearman 1.0), so the dev pick does not rest on the near-duplicates.", ""]
    (OUT / "RESULTS.md").write_text("\n".join(L))
    print("\n".join(L))


def main() -> None:
    cmds = {"dev": cmd_dev, "prereg": cmd_prereg, "build": cmd_build, "train": cmd_train, "devscore": cmd_devscore,
            "score": cmd_score, "report": cmd_report}
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=list(cmds))
    cmds[ap.parse_args().cmd]()


if __name__ == "__main__":
    main()
