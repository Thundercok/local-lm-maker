"""Stage 17: a copying (span-extraction) student for task 2; same frozen test and teacher data as stage 16.

  python -m tool_lm.distill.stage17 choose   # val only: rich linear + a small BiLSTM grid
  python -m tool_lm.distill.stage17 arms     # 4 arms with the chosen student, frozen test scored once each

Synthetic only (no real Agent P tool-call logs on this machine).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from tool_lm.distill import stage16 as S16
from tool_lm.distill import t2_span as P

OUT = Path("runs/distill_s17_span")
GRID = [dict(hid=128, word_drop=0.25), dict(hid=64, word_drop=0.25), dict(hid=256, word_drop=0.25),
        dict(hid=128, word_drop=0.0), dict(hid=128, word_drop=0.5), dict(hid=128, word_drop=0.25, layers=1)]


def make(spec: dict[str, Any], seed: int) -> Any:
    if spec["family"] == "linear_rich":
        return P.RichLinearToolSlot()
    return P.SpanBiLSTM(seed=seed, **{k: v for k, v in spec.items() if k != "family"})


def fit(st: Any, train: list[dict], val: list[dict], out: Path) -> Any:
    return st.fit(train, val) if isinstance(st, P.RichLinearToolSlot) else st.fit(train, val, out)


def cmd_choose(seed: int) -> None:
    S16.check_frozen()
    train, val = S16.rows(S16.DATA / "train.jsonl"), S16.rows(S16.DATA / "val.jsonl")
    res = []
    for spec in [{"family": "linear_rich"}] + [{"family": "span_bilstm", **g} for g in GRID]:
        t0 = time.time()
        st = fit(make(spec, seed), train, val, OUT / "choose" / str(len(res)))
        m, _ = S16.score([r["target"] for r in val], st.predict([r["input"] for r in val]))
        rec = {"spec": spec, "val": m, "params": st.n_params(), "fit_s": round(time.time() - t0, 1), "info": st.info()}
        res.append(rec)
        print(json.dumps({k: rec[k] for k in ("spec", "params", "fit_s")}), m["exact"], flush=True)
    best = max(range(len(res)), key=lambda i: (res[i]["val"]["exact"], -i))  # ties: earlier (default) config
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "choose.json").write_text(json.dumps({"runs": res, "chosen": res[best]["spec"]}, indent=2))
    print("chosen:", res[best]["spec"])


def cmd_arms(seed: int) -> None:
    S16.check_frozen()
    spec = json.loads((OUT / "choose.json").read_text())["chosen"]
    val, test = S16.rows(S16.DATA / "val.jsonl"), S16.rows(S16.TEST)
    golds = [r["target"] for r in test]
    s16 = {a: [x["ok"] for x in S16.rows(S16.OUT / "arms" / a / "test_preds.jsonl")] for a in ("a0_base", "a1_teacher", "a2_boundary", "a3_rewrites")}
    tea = [x["ok"] for x in (lambda tl: [{"ok": S16.score([r["target"]], [(t["raw"].strip().splitlines() or [""])[0].strip().strip("`")])[1][0]}
                                         for r, t in zip(test, tl)])(S16.rows(S16.OUT / "teacher" / "test_labels.jsonl"))]
    res: dict[str, Any] = {"student": spec, "seed": seed, "git": S16.git_hash(), "test_sha256": S16.sha(S16.TEST), "arms": {}}
    prev = None
    for name, train in S16.arm_data().items():
        st = fit(make(spec, seed), train, val, OUT / "arms" / name)
        preds = st.predict([r["input"] for r in test])
        m, ex = S16.score(golds, preds)
        mv, _ = S16.score([r["target"] for r in val], st.predict([r["input"] for r in val]))
        rec = {"train_rows": len(train), "test": m, "val": mv, "params": st.n_params(), "info": st.info(),
               "latency_ms_cpu_median": P.latency_ms(st, [r["input"] for r in test]),
               "vs_prev": S16.mcnemar(prev, ex) if prev else None, "vs_s16_linear_same_arm": S16.mcnemar(s16[name], ex),
               "vs_teacher": S16.mcnemar(tea, ex)}
        res["arms"][name] = rec
        S16.write(OUT / "arms" / name / "test_preds.jsonl",
                  [{"input": r["input"], "gold": r["target"], "pred": p, "kind": r["kind"], "ok": e} for r, p, e in zip(test, preds, ex)])
        print(name, json.dumps({k: rec[k] for k in ("test", "vs_prev", "vs_s16_linear_same_arm", "latency_ms_cpu_median")}), flush=True)
        prev = ex
    a0 = [x["ok"] for x in S16.rows(OUT / "arms" / "a0_base" / "test_preds.jsonl")]
    res["a3_vs_a0"] = S16.mcnemar(a0, prev)
    res["a0_vs_s16_a0"] = S16.mcnemar(s16["a0_base"], a0)
    (OUT / "arms.json").write_text(json.dumps(res, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["choose", "arms"])
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    (cmd_choose if a.cmd == "choose" else cmd_arms)(a.seed)


if __name__ == "__main__":
    main()
