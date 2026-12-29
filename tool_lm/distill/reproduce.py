"""Rebuild the task-2 students on a CPU from the committed results/ snapshot and compare with the recorded numbers.

  python -m tool_lm.distill.reproduce --list
  python -m tool_lm.distill.reproduce t2-primary                 # 3 seeds, ~10-20 min on a laptop CPU
  python -m tool_lm.distill.reproduce t2-baseline --seeds 42     # one seed: per-seed checks only

No GPU and no teacher: the teacher's labels are read from results/ (the expensive, hard-to-repeat part). Each target
retrains the students exactly as its stage did (same data, config, seeds, val_hard early stopping), then scores the
frozen tests and compares metrics and per-item predictions with the snapshot. Output: repro/<target>/report.json.
Small differences can come from a different torch build or thread count; the report gives both numbers, never hides them.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from statistics import mean
from typing import Any

from tool_lm.distill.snapshot import RESULTS, resolve

OUT = Path("repro")
SEEDS = (42, 1, 2)
VH = "distill_s18_valhard/val_hard.frozen.jsonl"
RULE_TRAIN = "distill_s16_task2/data/train.jsonl"
POOL = "distill_s21_overnight/pool.jsonl"  # its first 2670 rows are the stage 19 pool
TEST_V3 = "distill_s23_confirm/test_v3.frozen.jsonl"
MASSIVE = "distill_s24_massive/massive_test.frozen.jsonl"

TARGETS: dict[str, dict[str, Any]] = {
    "t2-baseline": {
        "what": "task-2 baseline: span student on rule data only (n=0), unmasked; stage 19 arm n0 -> stage 24 'baseline'",
        "n_pool": 0, "mask": False, "seed_results": "distill_s19_t2budget/arms/n0_s{seed}/result.json",
        "ensemble_checks": {"massive": (MASSIVE, "distill_s24_massive/preds/baseline.jsonl")},
    },
    "t2-primary": {
        "what": "task-2 confirmed recipe: n=2670 teacher items, BIO loss masked on abstain, 3-seed avg_prob; stage 22 -> stage 23/24 'primary'",
        "n_pool": 2670, "mask": True, "seed_results": "distill_s22_mask_tags/arms/n2670_s{seed}/result.json",
        "ensemble_checks": {"test_v3": (TEST_V3, "distill_s23_confirm/preds/primary.jsonl"),
                            "massive": (MASSIVE, "distill_s24_massive/preds/primary.jsonl")},
    },
}


def rows(p: Path) -> list[dict]:
    return [json.loads(l) for l in Path(p).open() if l.strip()]


def score(items: list[dict], preds: list[str]) -> dict[str, float]:
    from tool_lm.distill import stage16 as S16
    from tool_lm.distill import stage24 as S24

    golds = [r["target"] for r in items]
    m, _ = S16.score(golds, preds)
    return {"exact": m["exact"], "label_acc": round(100 * mean(S24.label_ok(golds, preds)), 2)}


def run(target: str, seeds: tuple[int, ...], threads: int, out: Path = OUT) -> dict[str, Any]:
    import torch

    from tool_lm.distill import stage16 as S16
    from tool_lm.distill import stage18 as S18
    from tool_lm.distill import stage20 as E
    from tool_lm.distill import t2_span as P

    torch.set_num_threads(threads)
    t = TARGETS[target]
    train = rows(resolve(RULE_TRAIN)) + rows(resolve(POOL))[: t["n_pool"]]
    vh = rows(resolve(VH))
    d = out / target
    d.mkdir(parents=True, exist_ok=True)
    rep: dict[str, Any] = {"target": target, "what": t["what"], "seeds": list(seeds), "threads": threads, "torch": torch.__version__,
                           "python": platform.python_version(), "machine": platform.machine(), "train_rows": len(train),
                           "per_seed": {}, "ensemble": {}}
    models, t0 = [], time.time()
    for s in seeds:
        t1 = time.time()
        st = P.SpanBiLSTM(seed=s, mask_abstain_tags=t["mask"], **S18.CFG).fit(train, vh, d / f"s{s}")
        got, _ = S16.score([r["target"] for r in vh], st.predict([r["input"] for r in vh]))
        want = json.loads(resolve(t["seed_results"].format(seed=s)).read_text())
        rep["per_seed"][str(s)] = {"val_hard_exact": {"recorded": want["val_hard"]["exact"], "reproduced": got["exact"]},
                                   "best_epoch": {"recorded": want.get("best_epoch"), "reproduced": st.best_epoch},
                                   "fit_s": round(time.time() - t1, 1)}
        print(f"{target} seed {s}: val_hard {got['exact']} (recorded {want['val_hard']['exact']}), "
              f"epoch {st.best_epoch} (recorded {want.get('best_epoch')})", flush=True)
        models.append(st)
    if tuple(seeds) == SEEDS:  # the recorded ensembles use all three seeds
        ens = E.Ensemble(models, [0.0] * len(models))
        for name, (test_rel, preds_rel) in t["ensemble_checks"].items():
            items = rows(resolve(test_rel))
            old = {x["input"]: x["pred"] for x in rows(resolve(preds_rel))}
            preds = ens.predict([r["input"] for r in items], "avg_prob")
            rec = [old[r["input"]] for r in items]
            rep["ensemble"][name] = {"recorded": score(items, rec), "reproduced": score(items, preds),
                                     "same_prediction": sum(a == b for a, b in zip(preds, rec)), "n": len(items)}
            print(f"{target} {name}: {rep['ensemble'][name]}", flush=True)
    else:
        rep["ensemble"] = "skipped: the recorded ensembles use seeds (42, 1, 2)"
    rep["cpu_min"] = round((time.time() - t0) / 60, 1)
    checks = [v["val_hard_exact"]["recorded"] == v["val_hard_exact"]["reproduced"] for v in rep["per_seed"].values()]
    if isinstance(rep["ensemble"], dict):
        checks += [v["recorded"] == v["reproduced"] for v in rep["ensemble"].values()]
    rep["all_match"] = all(checks)
    (d / "report.json").write_text(json.dumps(rep, indent=2))
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("target", nargs="?", choices=sorted(TARGETS))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--threads", type=int, default=2, help="CPU threads (default 2, to keep the machine usable)")
    a = ap.parse_args()
    if a.list or not a.target:
        for k, v in TARGETS.items():
            print(f"{k}: {v['what']}")
        return
    assert (RESULTS / "MANIFEST.json").exists(), "results/ snapshot missing"
    rep = run(a.target, tuple(a.seeds), a.threads)
    print(json.dumps({"all_match": rep["all_match"], "cpu_min": rep["cpu_min"], "report": str(OUT / a.target / "report.json")}))


if __name__ == "__main__":
    main()
