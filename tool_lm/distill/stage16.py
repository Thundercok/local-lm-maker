"""Stage 16: does the recipe generalize to a second task? Tool calls with argument slots (synthetic only).

  python -m tool_lm.distill.stage16 data      # write splits + boundary set, freeze test (sha256) before any training
  python -m tool_lm.distill.stage16 choose    # pick the student family on val (baseline data only)
  python -m tool_lm.distill.stage16 arms      # train every arm with the chosen student, score frozen test once each

Step 0 (go/no-go on real logs) could not run: there are no Agent P tool-call logs on this machine.
Every number here is on synthetic data from tool_lm/distill/t2_spec.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from math import comb
from pathlib import Path
from typing import Any

from tool_lm.distill import t2_spec as S

OUT = Path("runs/distill_s16_task2")
DATA = OUT / "data"
TEST = DATA / "test.frozen.jsonl"


def rows(p: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in Path(p).open() if l.strip()]


def write(p: Path, rs: list[dict[str, Any]]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=True) + "\n" for r in rs))


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def cmd_data(seed: int) -> None:
    if TEST.exists():
        raise SystemExit(f"{TEST} exists: the test is frozen; refusing to overwrite")
    d = S.generate(seed=seed)
    write(DATA / "train.jsonl", d["train"])
    write(DATA / "val.jsonl", d["val"])
    write(TEST, d["test"])
    write(DATA / "boundary.jsonl", S.boundary_items())
    man = {"seed": seed, "git": git_hash(), "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "test_sha256": sha(TEST), "n": {k: len(v) for k, v in d.items()}, "boundary_n": len(S.boundary_items()),
           "test_first_words_shared_with_train": sorted({S.first_word(r["input"]) for r in d["train"]} & {S.first_word(r["input"]) for r in d["test"]})}
    (DATA / "manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps(man, indent=2))


def check_frozen() -> None:
    man = json.loads((DATA / "manifest.json").read_text())
    assert sha(TEST) == man["test_sha256"], "frozen test changed"


# ---------------------------------------------------------------- scoring
def score(golds: list[str], preds: list[str]) -> tuple[dict[str, Any], list[bool]]:
    n = len(golds)
    ex, vj, vs, tool, slot_tot, slot_ok, call_n, call_ok = [], 0, 0, 0, 0, 0, 0, 0
    for g, p in zip(golds, preds):
        go = json.loads(g)
        c = S.validate(p)
        vj += c.valid_json
        vs += c.valid_schema
        po = c.obj if c.valid_json and isinstance(c.obj, dict) else None
        ex.append(po == go)
        tool += S.label_of(po) == S.label_of(go)
        if go["tool"] != "abstain":
            call_n += 1
            same_tool = po is not None and po.get("tool") == go["tool"] and isinstance(po.get("args"), dict)
            call_ok += same_tool and po["args"] == go["args"]
            for k, v in go["args"].items():
                slot_tot += 1
                slot_ok += same_tool and po["args"].get(k) == v
    pct = lambda a, b: round(100 * a / max(b, 1), 2)
    return ({"n": n, "exact": pct(sum(ex), n), "valid_json": pct(vj, n), "valid_schema": pct(vs, n), "tool_acc": pct(tool, n),
             "arg_exact": pct(call_ok, call_n), "per_slot": pct(slot_ok, slot_tot), "n_calls": call_n, "n_slots": slot_tot}, ex)


def exact_mcnemar_p(fixed: int, broken: int) -> float:
    """Unrounded exact two-sided binomial p; compare this, not mcnemar()["p"], against alpha."""
    m = fixed + broken
    return 1.0 if m == 0 else min(1.0, 2 * sum(comb(m, i) for i in range(min(fixed, broken) + 1)) / 2**m)


def mcnemar(a: list[bool], b: list[bool]) -> dict[str, Any]:
    """b vs a: fixed = b right & a wrong; broken = a right & b wrong; exact two-sided binomial p."""
    fixed = sum(y and not x for x, y in zip(a, b))
    broken = sum(x and not y for x, y in zip(a, b))
    return {"fixed": fixed, "broken": broken, "p": float(f"{exact_mcnemar_p(fixed, broken):.2g}")}


# ---------------------------------------------------------------- students
def fit_student(kind: str, train: list[dict], val: list[dict], seed: int, out: Path) -> Any:
    from tool_lm.distill import t2_students as T

    if kind == "linear":
        return T.LinearToolSlot().fit(train, val)
    return T.TinyGen(preset=kind, seed=seed).fit(train, val, out)


def cmd_choose(seed: int) -> None:
    check_frozen()
    train, val = rows(DATA / "train.jsonl"), rows(DATA / "val.jsonl")
    res = {}
    for kind in ("linear", "tiny", "small"):
        t0 = time.time()
        st = fit_student(kind, train, val, seed, OUT / "choose" / kind)
        m, _ = score([r["target"] for r in val], st.predict([r["input"] for r in val]))
        res[kind] = {**m, "fit_seconds": round(time.time() - t0, 1), "params": st.n_params(), "info": st.info()}
        print(kind, res[kind], flush=True)
    best = max(res, key=lambda k: (res[k]["exact"], k == "linear"))
    res["chosen"] = best
    (OUT / "choose.json").write_text(json.dumps(res, indent=2))
    print("chosen:", best)


def arm_data() -> dict[str, list[dict]]:
    base = rows(DATA / "train.jsonl")
    tea = OUT / "teacher"
    para = rows(tea / "para.jsonl") if (tea / "para.jsonl").exists() else []
    new = rows(tea / "new_kept.jsonl") if (tea / "new_kept.jsonl").exists() else []
    bnd = rows(DATA / "boundary.jsonl")
    rew = rows(tea / "rewrites.jsonl") if (tea / "rewrites.jsonl").exists() else []
    a1 = base + para + new
    return {"a0_base": base, "a1_teacher": a1, "a2_boundary": a1 + bnd, "a3_rewrites": a1 + bnd + rew}


def cmd_arms(seed: int, student: str | None) -> None:
    check_frozen()
    student = student or json.loads((OUT / "choose.json").read_text())["chosen"]
    val, test = rows(DATA / "val.jsonl"), rows(TEST)
    golds = [r["target"] for r in test]
    cost = json.loads((OUT / "teacher" / "cost.json").read_text()) if (OUT / "teacher" / "cost.json").exists() else {}
    gpu = {"a0_base": 0.0, "a1_teacher": cost.get("para", 0) + cost.get("new_gen", 0) + cost.get("new_label", 0),
           "a2_boundary": 0.0, "a3_rewrites": cost.get("rewrites", 0)}
    res: dict[str, Any] = {"student": student, "seed": seed, "git": git_hash(), "test_sha256": sha(TEST), "arms": {}}
    prev, cum = None, 0.0
    for name, train in arm_data().items():
        t0 = time.time()
        st = fit_student(student, train, val, seed, OUT / "arms" / name)
        fit_s = time.time() - t0
        preds = st.predict([r["input"] for r in test])
        m, ex = score(golds, preds)
        mv, _ = score([r["target"] for r in val], st.predict([r["input"] for r in val]))
        cum += gpu[name]
        rec = {"train_rows": len(train), "test": m, "val": mv, "student_fit_cpu_s": round(fit_s, 1),
               "teacher_gpu_min_added": round(gpu[name] / 60, 1), "teacher_gpu_min_cumulative": round(cum / 60, 1),
               "info": st.info(), "vs_prev": mcnemar(prev, ex) if prev else None}
        res["arms"][name] = rec
        write(OUT / "arms" / name / "test_preds.jsonl",
              [{"input": r["input"], "gold": r["target"], "pred": p, "kind": r["kind"], "ok": e} for r, p, e in zip(test, preds, ex)])
        print(name, json.dumps(rec), flush=True)
        prev = ex
    res["a3_vs_a0"] = mcnemar([x["ok"] for x in rows(OUT / "arms" / "a0_base" / "test_preds.jsonl")],
                              [x["ok"] for x in rows(OUT / "arms" / "a3_rewrites" / "test_preds.jsonl")])
    (OUT / f"arms_{student}.json").write_text(json.dumps(res, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["data", "choose", "arms"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--student", default=None, help="override the val choice (linear|tiny|small)")
    a = ap.parse_args()
    {"data": lambda: cmd_data(a.seed), "choose": lambda: cmd_choose(a.seed), "arms": lambda: cmd_arms(a.seed, a.student)}[a.cmd]()


if __name__ == "__main__":
    main()
