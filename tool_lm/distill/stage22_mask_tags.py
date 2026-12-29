"""Stage 22: controlled 1-variable test — mask BIO tag_loss on abstain:* items (mask_abstain_tags=True).

Compares directly against stage 19/21 unmasked SpanBiLSTM at the same n, seeds, pool, config, and val_hard selection.
  python -m tool_lm.distill.stage22_mask_tags --arms 2670
  python -m tool_lm.distill.stage22_mask_tags --arms 2670 7104
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from statistics import mean, stdev

import torch

from tool_lm.distill import stage16 as S16
from tool_lm.distill import stage18 as S18
from tool_lm.distill import stage20 as E
from tool_lm.distill import stage21 as S21
from tool_lm.distill import t2_span as P
from tool_lm.distill import t2_spec as S

OUT = Path("runs/distill_s22_mask_tags")


def rows(p: Path) -> list[dict]:
    return [json.loads(l) for l in Path(p).open() if l.strip()]


def tool_of(t: str) -> str | None:
    try:
        return json.loads(t).get("tool")
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arms", type=int, nargs="+", default=[2670])
    args = ap.parse_args()

    S21.check_v2()
    base = rows(S16.DATA / "train.jsonl")
    pool = rows(S21.OUT / "pool.jsonl")
    vh = rows(S18.VH)
    tests = {"test": rows(S16.TEST), "test_v2": rows(S21.TV2)}
    ab_idxs = [i for i, l in enumerate(S.LABELS) if l.startswith("abstain")]
    seeds = S18.SEEDS

    OUT.mkdir(parents=True, exist_ok=True)
    rep = {"mask_abstain_tags": True, "seeds": seeds, "arms": {}}

    for n in args.arms:
        models, vhx, per_seed = [], [], {}
        for seed in seeds:
            d = OUT / "arms" / f"n{n}_s{seed}"
            res_p = d / "result.json"
            if res_p.exists() and (d / "best.pt").exists():
                res = json.loads(res_p.read_text())
                st = E.load(d / "best.pt")
            else:
                t0 = time.time()
                st = P.SpanBiLSTM(seed=seed, mask_abstain_tags=True, **S18.CFG).fit(base + pool[:n], vh, d)
                fit_s = time.time() - t0
                mvh, _ = S16.score([r["target"] for r in vh], st.predict([r["input"] for r in vh]))
                res = {"n": n, "seed": seed, "val_hard": mvh, "best_epoch": st.best_epoch, "fit_s": round(fit_s, 1)}
                res_p.write_text(json.dumps(res, indent=2))
                print(f"trained n={n} s={seed} val_hard={mvh['exact']:.2f} ep={st.best_epoch} s={fit_s:.1f}", flush=True)
            models.append(st)
            vhx.append(res["val_hard"]["exact"])
            per_seed[seed] = res

        ens = E.Ensemble(models, vhx)
        arm_rep = {"n": n, "val_hard": [per_seed[s]["val_hard"]["exact"] for s in seeds]}
        for tname, test in tests.items():
            texts = [r["input"] for r in test]
            golds = [r["target"] for r in test]
            gtools = [tool_of(g) for g in golds]
            singles = []
            for s, m in zip(seeds, models):
                preds = m.predict(texts)
                mt, ok = S16.score(golds, preds)
                S16.write(OUT / "preds" / tname / f"n{n}_s{s}.jsonl",
                          [{"input": r["input"], "gold": r["target"], "pred": x, "kind": r["kind"], "ok": e}
                           for r, x, e in zip(test, preds, ok)])
                singles.append(mt["exact"])
            epreds = ens.predict(texts, "vote")
            em, eok = S16.score(golds, epreds)
            S16.write(OUT / "preds" / tname / f"n{n}_ens.jsonl",
                      [{"input": r["input"], "gold": r["target"], "pred": x, "kind": r["kind"], "ok": e}
                       for r, x, e in zip(test, epreds, eok)])
            pred_ab = sum((tool_of(p) == "abstain") for p in epreds)
            tool_ok = round(100 * sum(tool_of(p) == gt for p, gt in zip(epreds, gtools)) / len(golds), 2)

            # Check false-abstain hidden span recovery (avg_prob, same diagnostic as stage 21)
            all_ps = [E.probs(m, texts) for m in models]
            labels, tags = models[0].labels, models[0].tags
            fa_tot = fa_tool_ok = fa_empty_span = fa_exact = 0
            for i in range(len(texts)):
                if gtools[i] == "abstain":
                    continue
                pc = torch.stack([p[i][0] for p in all_ps]).mean(0)
                pt = torch.stack([p[i][1] for p in all_ps]).mean(0)
                if int(pc.argmax()) in ab_idxs:
                    fa_tot += 1
                    pc2 = pc.clone()
                    for ai in ab_idxs:
                        pc2[ai] = -1
                    lbl2 = labels[int(pc2.argmax())]
                    if tool_of(S.assemble(lbl2, {})) == gtools[i]:
                        fa_tool_ok += 1
                        tg = [tags[j] for j in pt.argmax(-1).tolist()]
                        sp = S.decode_spans(texts[i], tg)
                        if not sp:
                            fa_empty_span += 1
                        if S.assemble(lbl2, sp) == golds[i]:
                            fa_exact += 1

            # Compare vs unmasked stage 21 ensemble
            old_ens = S21._ok(tname, n, "ens")
            mc = S16.mcnemar(old_ens, eok)
            arm_rep[tname] = {
                "single_mean": round(mean(singles), 2),
                "single_sd": round(stdev(singles), 2) if len(singles) > 1 else None,
                "single_per_seed": singles,
                "ensemble_vote": em["exact"],
                "ensemble_tool_ok": tool_ok,
                "ensemble_pred_abstain": pred_ab,
                "vs_unmasked_ens": mc,
                "false_abstain_diag": {
                    "fa_tot": fa_tot,
                    "fa_top2_tool_ok": fa_tool_ok,
                    "fa_empty_spans": fa_empty_span,
                    "fa_rescued_exact": fa_exact,
                },
            }
        rep["arms"][str(n)] = arm_rep
        print(json.dumps(arm_rep, indent=2), flush=True)

    (OUT / "report.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
