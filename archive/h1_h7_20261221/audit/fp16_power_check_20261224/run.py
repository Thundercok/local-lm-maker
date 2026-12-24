"""Exploratory post-hoc check of the fp16 nulls (H6/H7) against the 4-bit H3 effect.

Reads only committed raw files; trains and generates nothing. Written 2026-12-24, after all
results were known, so every number here is exploratory and must be labelled as such.

1. Recomputes every stored exact McNemar p from its discordant counts (audit of results.json).
2. Checks whether the 4-bit and fp16 runs share evaluation items (by item id).
3. Monte Carlo power of the fp16 primary test (exact McNemar, alpha 0.05, per seed) if the true
   effect had the 4-bit discordance pattern, at the shared-B1 sizes the fp16 runs reached.

Usage (from archive/h1_h7_20261221): python audit/fp16_power_check_20261224/run.py
"""
from __future__ import annotations

import json
import random
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SEED = 20261224
REPS = 20000
ALPHA = 0.05

RUNS = {
    "H3_4bit_s0": ("audit/trace_source_20261117/results.json", "H3_self_vs_human", None),
    "H3_4bit_s1": ("audit/trace_source_seed1_20261119/results.json", "H3_self_vs_human", None),
    "H5_llama_fp16": ("audit/llama31_trace_source_20261127/run_llama31_h5/results.json", "H5_primary_B1", ("seed0", "seed1")),
    "H6_qwen_fp16_194": ("audit/qwen3_strict_ablation_20261201/run_qwen3_h6/results.json", "H5_primary_B1", ("seed0", "seed1")),
    "H7_qwen_fp16_229": ("audit/qwen3_fp16_229_control_20261201/run_qwen3_h7/results.json", "H5_primary_B1", ("seed0", "seed1")),
}
EVAL_IDS = {
    "H3_4bit": "audit/trace_source_20261117/eval_self/tuned.jsonl",
    "H5_llama_fp16": "audit/llama31_trace_source_20261127/run_llama31_h5/eval_self_s0/tuned.jsonl",
    "H6_H7_qwen_fp16": "audit/qwen3_fp16_229_control_20261201/run_qwen3_h7/eval_self_s0/tuned.jsonl",
}


def exact_mcnemar_p(only_x: int, only_y: int) -> float:
    """Two-sided exact binomial test on the discordant pairs, p = min(1, 2 * smaller tail)."""
    n = only_x + only_y
    if n == 0:
        return 1.0
    k = min(only_x, only_y)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def power(n: int, p_disc: float, p_fav: float, rng: random.Random, reps: int = REPS) -> float:
    hits = 0
    for _ in range(reps):
        d = sum(rng.random() < p_disc for _ in range(n))
        k = sum(rng.random() < p_fav for _ in range(d))
        hits += exact_mcnemar_p(k, d - k) < ALPHA
    return hits / reps


def tests() -> dict[str, dict]:
    out = {}
    for name, (path, key, seeds) in RUNS.items():
        block = json.loads((ROOT / path).read_text())[key]
        for s in seeds or (None,):
            t = block[s] if s else block
            label = f"{name}_{s}" if s else name
            p_re = exact_mcnemar_p(t["only_x"], t["only_y"])
            out[label] = {"n": t["n"], "only_x": t["only_x"], "only_y": t["only_y"], "diff": round(t["diff"], 4),
                          "p_stored": t["p"], "p_recomputed": p_re, "p_matches": abs(p_re - t["p"]) < 1e-9}
    return out


def overlap() -> dict[str, int]:
    ids = {k: {json.loads(line)["id"] for line in (ROOT / p).open()} for k, p in EVAL_IDS.items()}
    names = list(ids)
    res = {f"n_{k}": len(v) for k, v in ids.items()}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            res[f"{a}&{b}"] = len(ids[a] & ids[b])
    return res


def main() -> None:
    t = tests()
    h3 = [t["H3_4bit_s0"], t["H3_4bit_s1"]]
    disc = sum(r["only_x"] + r["only_y"] for r in h3)
    p_disc = disc / sum(r["n"] for r in h3)
    p_fav = sum(r["only_x"] for r in h3) / disc
    rng = random.Random(SEED)
    sizes = sorted({r["n"] for k, r in t.items() if k.startswith(("H6", "H7"))} | {140, 200, 300})
    pw = {str(n): power(n, p_disc, p_fav, rng) for n in sizes}
    fp16 = [r for k, r in t.items() if k.startswith(("H6", "H7"))]
    fp16_disc_rate = sum(r["only_x"] + r["only_y"] for r in fp16) / sum(r["n"] for r in fp16)
    res = {
        "note": "exploratory, post hoc (written 2026-12-24 after all results were known); not pre-registered",
        "seed": SEED, "reps": REPS, "alpha": ALPHA,
        "tests": t,
        "all_stored_p_recompute": all(r["p_matches"] for r in t.values()),
        "eval_item_overlap": overlap(),
        "h3_4bit_pattern": {"discordant_rate": round(p_disc, 4), "share_favouring_self": round(p_fav, 4)},
        "fp16_qwen_discordant_rate": round(fp16_disc_rate, 4),
        "power_if_4bit_pattern_held": pw,
    }
    (OUT / "results.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
