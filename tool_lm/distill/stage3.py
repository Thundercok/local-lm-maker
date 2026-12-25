"""Stage 3: linear student (CPU, seconds per fit). Two parts, each writes <out-dir>/<part>.json.

  A: data ablation  orig / orig+para / orig+pool / orig+para+pool
  B: selection curve on base = orig+para, adding k pool items chosen by
       random (5 draws) | uncertain (lowest max-prob, needs no teacher label to pick) | errors (student wrong)
     for each k in --ks.
Every arm stores per-item correctness on test_id / test_ood so paired tests can be run later.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch

from tool_lm.distill.linear import LinearStudent, load_rows

D = Path("tool_lm/data/splits_v2")
S1 = Path("runs/distill_s1_qwen3_8b")
S2 = Path("runs/distill_s2_try")


def strip(rows: list[dict]) -> list[dict]:
    return [{"input": r["input"], "target": r["target"]} for r in rows]


def evaluate(s: LinearStudent, tests: dict[str, list[dict]], strict: dict[str, list[int]]) -> dict:
    out: dict = {"wd": s.wd, "val_acc": round(100 * s.val_acc, 2), "correct": {}, "acc": {}}
    for sp, rows in tests.items():
        pred = s.predict([r["input"] for r in rows])
        c = [int(p == r["target"]) for p, r in zip(pred, rows)]
        out["correct"][sp] = c
        out["acc"][sp] = round(100 * sum(c) / len(c), 2)
    for name, idx in strict.items():
        c = out["correct"]["test_ood"]
        out["acc"][name] = round(100 * sum(c[i] for i in idx) / len(idx), 2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--part", choices=["A", "B"], required=True)
    ap.add_argument("--ks", default="50,100,200,400,800,1439")
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--out-dir", default="runs/distill_s3_linear")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    orig, val = strip(load_rows(D / "train.jsonl")), load_rows(D / "val.jsonl")
    para = strip(load_rows(S1 / "teacher/paraphrases.jsonl"))
    pool = strip(load_rows(S2 / "explore/pool.jsonl"))
    tests = {sp: load_rows(D / f"{sp}.jsonl") for sp in ("test_id", "test_ood")}
    strict = {
        "test_ood_strict": json.loads((S1 / "audit.json").read_text())["strict_subset_idx"],
        "test_ood_strict_v2": json.loads((S2 / "audit_s2.json").read_text())["strict_subset_idx"],
    }
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res: dict = {"part": args.part, "n": {"orig": len(orig), "para": len(para), "pool": len(pool)}, "arms": {}}

    def run(name: str, train: list[dict], extra: dict | None = None) -> LinearStudent:
        t = time.time()
        s = LinearStudent().fit(train, val)
        r = evaluate(s, tests, strict)
        r.update({"n_train": len(train), "fit_s": round(time.time() - t, 1), "n_params": s.n_params(), **(extra or {})})
        res["arms"][name] = r
        print(name, r["acc"], f"{r['fit_s']}s", flush=True)
        return s

    if args.part == "A":
        s = run("orig", orig)
        run("orig+para", orig + para)
        run("orig+pool", orig + pool)
        s_all = run("orig+para+pool", orig + para + pool)
        # size + single-request latency of the largest student
        lat = []
        for r in tests["test_ood"][:200]:
            t = time.perf_counter()
            s_all.predict([r["input"]])
            lat.append((time.perf_counter() - t) * 1e3)
        res["deploy"] = {"n_params": s_all.n_params(), "fp32_mb": round(4 * s_all.n_params() / 2**20, 1),
                         "n_features": len(s_all.V), "latency_ms_median": round(statistics.median(lat), 3)}
        s_all.save(out / "linear_orig_para_pool.pt")
    else:
        base = orig + para
        s0 = LinearStudent().fit(base, val)
        pr = s0.proba([r["input"] for r in pool])
        conf = pr.max(1).values.tolist()
        pred = [s0.labels[i] for i in pr.argmax(1).tolist()]
        wrong = [i for i, (p, r) in enumerate(zip(pred, pool)) if p != r["target"]]
        res["student0"] = {"pool_acc": round(100 * (len(pool) - len(wrong)) / len(pool), 2), "n_errors": len(wrong)}
        print("student0 pool acc", res["student0"], flush=True)
        by_unc = sorted(range(len(pool)), key=lambda i: conf[i])
        for k in [int(x) for x in args.ks.split(",")]:
            k = min(k, len(pool))
            for d in range(args.draws):
                idx = random.Random(d).sample(range(len(pool)), k)
                run(f"random_k{k}_d{d}", base + [pool[i] for i in idx], {"k": k, "strategy": "random", "draw": d})
                if k == len(pool):
                    break
            idx = by_unc[:k]
            run(f"uncertain_k{k}", base + [pool[i] for i in idx], {"k": k, "strategy": "uncertain", "errors_in_sel": len(set(idx) & set(wrong))})
            ke = min(k, len(wrong))
            idx = random.Random(0).sample(wrong, ke)
            run(f"errors_k{k}", base + [pool[i] for i in idx], {"k": ke, "strategy": "errors"})
    (out / f"{args.part}{'_' + args.ks.replace(',', '-') if args.part == 'B' else ''}.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
