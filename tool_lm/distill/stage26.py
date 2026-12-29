"""Stage 26 (task 2): fine-tune a small pretrained LM, or train a small student from scratch? Same data, human-written test.

  python -m tool_lm.distill.stage26 preview   # rule labels on CLINC150, for a label check before anything is frozen
  python -m tool_lm.distill.stage26 smoke     # 1 short training run, crash check only (val_hard, never the test)
  python -m tool_lm.distill.stage26 prereg    # arms, config, primary test; written before the test file exists
  python -m tool_lm.distill.stage26 build     # clinc_test.frozen.jsonl + sha256
  python -m tool_lm.distill.stage26 train     # LoRA on Qwen2.5-0.5B-Instruct-4bit: 2 data arms x 3 seeds, epoch by val_hard
  python -m tool_lm.distill.stage26 score     # every predictor on the frozen test exactly once
  python -m tool_lm.distill.stage26 report    # report.json + RESULTS.md

CLINC150 (Larson et al. 2019, CC BY 3.0): requests written by crowd workers, with intent labels. Task-2 gold labels come
from the fixed rules in `label` over the CLINC intent and the text (proxy gold, label level only). Requests the rules
cannot label safely are left out. No CLINC text is used for training or for any choice.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

OUT = Path("runs/distill_s26_pretrained")
RAW, PREREG, TEST, MAN = OUT / "raw" / "data_full.json", OUT / "prereg.json", OUT / "clinc_test.frozen.jsonl", OUT / "manifest.json"
SOURCE = "https://github.com/clinc/oos-eval data/data_full.json @ 828f8093932c8fe6ca7936c3d2e52903b1c523de"
SMALL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
SEED, SEEDS, N_TEACHER = 26, (42, 1, 2), 2670
# scale 10 without clipping collapsed into repeated text (loss jumped between 0.3 and 3.1); scale 2 + clipping was chosen on val_hard only
CFG = {"rank": 16, "scale": 2.0, "dropout": 0.0, "num_layers": 24, "lr": 2e-4, "warmup": 20, "clip": 1.0, "batch": 8, "epochs": 2, "weight_decay": 0.01}
SYSTEM = "Desktop assistant request to tool-call JSON."
FT_ARMS = {"ft_base": 0, "ft_teacher": N_TEACHER}
SCRATCH = {"scratch_base": "runs/distill_s19_t2budget/arms/n0", "scratch_teacher": "runs/distill_s22_mask_tags/arms/n2670"}
TOOL_KINDS = ("set_timer", "create_event", "set_reminder", "set_volume", "convert_units")
QUOTA = {"set_timer": 45, "create_event": 45, "set_reminder": 45, "set_volume": 45, "convert_units": 45, "missing_timer": 25,
         "missing_event": 25, "missing_reminder": 25, "missing_volume": 25, "missing_convert": 25, "out_of_scope": 100}
OOS_INTENTS = ("weather", "make_call", "text", "book_flight", "book_hotel", "restaurant_reservation", "uber", "order", "pay_bill", "translate")
BOOT = 10000

# ---------------------------------------------------------------- label rules
DAY = re.compile(r"\b(today|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday)(?:'?s)?\b")
NUMW = ("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen "
        "twenty thirty forty fifty sixty seventy eighty ninety hundred").split()
NUM = re.compile(r"\d+(?:\.\d+)?|\b(?:" + "|".join(NUMW) + r")\b")
# any date or time that is not one of the task's nine day words
WHEN = re.compile(r"\d|\b(?:hours?|minutes?|seconds?|tonight|later|noon|midnight|morning|afternoon|evening|night|day|week|weekend|month|year|"
                  r"january|february|feb|march|april|may|june|july|august|september|october|november|december|first|second|third|"
                  r"\w+(?:th|st|nd|rd) of|daily|every|soon|time|" + "|".join(NUMW) + r")\b")
REMOVE = re.compile(r"\b(?:clear|delete|remove|erase|cancel|off|rid|take|out|open|free)\b")
ASK = re.compile(r"\b(?:how|what|who|where|when|why|which|walk me|process|steps|trouble|explain|available|availability|is there)\b")
UNITS = {u: k for k, us in {
    "inch": "inch inches", "cm": "cm centimeter centimeters", "mm": "millimeter millimeters", "m": "meter meters", "km": "kilometer kilometers",
    "ft": "foot feet", "yd": "yard yards", "mi": "mile miles", "kg": "kg kilo kilos kilogram kilograms", "g": "gram grams", "mg": "milligram milligrams",
    "lb": "pound pounds", "oz": "ounce ounces", "l": "liter liters", "ml": "ml milliliter milliliters", "gal": "gallon gallons", "qt": "quart quarts",
    "pt": "pint pints", "cup": "cup cups", "tbsp": "tablespoon tablespoons", "tsp": "teaspoon teaspoons", "c": "celsius celcius",
    "f": "fahrenheit"}.items() for u in us.split()}


def label(intent: str, text: str) -> tuple[str, str] | None:
    """(kind, task-2 label) for one CLINC request, or None when the rules cannot decide safely."""
    t = " " + text.strip().lower() + " "
    if intent == "oos" or intent in OOS_INTENTS:
        return "out_of_scope", "abstain:out_of_scope"
    if intent == "timer":
        if re.search(r"alarm|second|hour|\(x\)|pm\b|\bhow\b|\bwho\b", t):
            return None
        if re.search(r"(?:" + NUM.pattern + r")[ -]*min(?:ute)?s?\b", t):
            return "set_timer", "set_timer"
        return ("missing_timer", "abstain:missing_argument") if "timer" in t and not NUM.search(t) else None
    if intent == "change_volume":
        if "volume" not in t or re.search(r"\b(?:max|maximum|full|mute|half|all the way)\b", t):
            return None
        return ("set_volume", "set_volume") if re.search(r"\d", t) else ("missing_volume", "abstain:missing_argument") if not NUM.search(t) else None
    if intent == "measurement_conversion":
        units = {UNITS[w] for w in re.findall(r"[a-z]+", t) if w in UNITS}
        if len(units) != 2 or re.search(r"\bhalf\b", t):
            return None
        if len(NUM.findall(t)) == 1:
            return "convert_units", "convert_units"
        if not NUM.search(t) and "convert" in t and not ASK.search(t) and not re.search(r"\ban? (?:" + "|".join(UNITS) + r")\b", t):
            return "missing_convert", "abstain:missing_argument"
        return None
    if intent in ("reminder_update", "calendar_update", "schedule_meeting"):
        if REMOVE.search(t) and intent != "reminder_update" or ASK.search(t):
            return None
        days = DAY.findall(t)
        if intent == "reminder_update":
            if "remind" not in t:
                return None
            if len(days) == 1:  # needs something to be reminded of
                return ("set_reminder", "set_reminder") if re.search(r"\b(?:to|pay) \w+", t.replace("to me", "")) else None
            return ("missing_reminder", "abstain:missing_argument") if not days and not WHEN.search(t) else None
        if intent == "schedule_meeting" and ("meeting" not in t or re.search(r"\b(?:room|rooms|space|conference)\b", t)):
            return None
        if intent == "calendar_update" and (not re.search(r"\b(?:add|put|schedule|write|note|mark)\b", t) or re.search(r"\b(?:something|item|event)\b", t)):
            return None
        if len(days) == 1 and "after tomorrow" not in t:
            return "create_event", "create_event"
        return ("missing_event", "abstain:missing_argument") if not days and not WHEN.search(t) else None
    return None


def candidates(raw: dict[str, list], seen: set[str]) -> dict[str, list[dict]]:
    """Rule-labelled CLINC requests by kind; unique, ASCII, and never an input that any student or teacher job has used."""
    by: dict[str, list[dict]] = defaultdict(list)
    used = set(seen)
    for sp in sorted(raw):
        for text, intent in raw[sp]:
            key = text.strip().lower()
            m = label(intent, text)
            if m is None or key in used or not text.isascii() or not 3 <= len(key) <= 200:
                continue
            used.add(key)
            by[m[0]].append({"input": text.strip(), "label": m[1], "kind": m[0], "intent": intent, "partition": sp})
    return by


def sample(by: dict[str, list[dict]], seed: int = SEED) -> list[dict]:
    r = random.Random(seed)
    out: list[dict] = []
    for kind, n in QUOTA.items():
        pool = sorted(by.get(kind, []), key=lambda z: z["input"])
        r.shuffle(pool)
        if kind == "out_of_scope":  # half CLINC's own out-of-scope queries, half clear out-of-scope intents
            a, b = [z for z in pool if z["intent"] == "oos"], [z for z in pool if z["intent"] != "oos"]
            pool = a[: n // 2] + b[: n - n // 2]
        out += pool[:n]
    r.shuffle(out)
    return out


# ---------------------------------------------------------------- data
def rows(p: Path) -> list[dict]:
    return [json.loads(l) for l in Path(p).open() if l.strip()]


def train_rows(n: int) -> list[dict]:
    from tool_lm.distill import stage16 as S16
    from tool_lm.distill import stage21 as S21

    return rows(S16.DATA / "train.jsonl") + rows(S21.OUT / "pool.jsonl")[:n]


def seen_inputs() -> set[str]:
    from tool_lm.distill import stage16 as S16
    from tool_lm.distill import stage18 as S18

    return {r["input"].strip().lower() for r in train_rows(10**9) + rows(S16.DATA / "val.jsonl") + rows(S18.VH)}


def pred_label(p: str | None) -> str | None:
    from tool_lm.distill import t2_spec as S

    c = S.validate(p or "")
    return S.label_of(c.obj) if c.valid_json and isinstance(c.obj, dict) else None


def cmd_preview() -> None:
    by = candidates(json.loads(RAW.read_text()), seen_inputs())
    r = random.Random(0)
    for k in QUOTA:
        print(f"\n## {k}: {len(by[k])} available, quota {QUOTA[k]}")
        for z in r.sample(by[k], min(24 if k != "out_of_scope" else 30, len(by[k]))):
            print("  ", z["input"])


def cmd_prereg() -> None:
    from tool_lm.distill import stage16 as S16

    if PREREG.exists() or TEST.exists():
        raise SystemExit("prereg/test already exist; refusing to overwrite")
    OUT.mkdir(parents=True, exist_ok=True)
    PREREG.write_text(json.dumps({
        "question": "On human-written requests, does fine-tuning a small pretrained LM beat training a small student from scratch on the same data?",
        "test": f"CLINC150 requests labelled by stage26.label; quotas {QUOTA} (fewer where CLINC has fewer); exact repeats of any training, teacher or validation input removed",
        "primary_metric": "label accuracy: tool name, or abstain reason, equal to the rule label; raw greedy output, no constrained decoding",
        "arms": {"ft_teacher": f"{SMALL} + LoRA, rule train (2400) + teacher pool[:{N_TEACHER}], seed 42 alone (primary)",
                 "ft_base": "same, rule train only, seed 42", "ft_*_s1, ft_*_s2": "extra seeds, for mean and sd only",
                 "scratch_teacher": "stage 22 masked n=2670, 3-seed avg_prob ensemble (same training rows as ft_teacher)",
                 "scratch_base": "stage 19 n=0, 3-seed avg_prob ensemble (same training rows as ft_base)",
                 "small_prompt": f"{SMALL} with the stage 16 few-shot prompt, no training", "teacher": "Qwen3-8B-4bit with the same prompt"},
        "config": CFG, "config_note": "scale, clip and epochs set after a failed smoke run, on val_hard only, before the test file existed", "seeds": SEEDS, "epoch_selection": "best val_hard exact, earliest on ties (same rule as the scratch students)",
        "primary_test": "ft_teacher (one model) vs scratch_teacher AND vs scratch_base (3-model ensembles), exact two-sided McNemar. "
                        "GO (fine-tuning becomes the train step) if ft_teacher is higher than both with p < 0.05 in both; "
                        "KILL if it is not higher than either one; otherwise not conclusive",
        "secondary": "ft_teacher vs ft_base (does teacher data help a pretrained student?); vs small_prompt; vs teacher; refusal rate on tool items; "
                     "per-kind and macro accuracy; valid JSON; seconds to train; ms per request; size on disk",
        "scoring_once": "each predictor scored on the frozen file once; predictions saved; a rerun refuses to overwrite",
        "git": S16.git_hash(), "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2))
    print("prereg written")


def cmd_build() -> None:
    from tool_lm.distill import stage16 as S16

    if TEST.exists():
        raise SystemExit(f"{TEST} is frozen; refusing to overwrite")
    assert PREREG.exists(), "write prereg first"
    by = candidates(json.loads(RAW.read_text()), seen_inputs())
    test = sample(by)
    S16.write(TEST, test)
    man = {"n": len(test), "by_kind": dict(Counter(r["kind"] for r in test)), "available": {k: len(v) for k, v in by.items()}, "seed": SEED,
           "test_sha256": S16.sha(TEST), "raw_sha256": S16.sha(RAW), "prereg_sha256": S16.sha(PREREG), "source": SOURCE, "license": "CC BY 3.0",
           "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    MAN.write_text(json.dumps(man, indent=2))
    print(json.dumps(man, indent=2))


def check() -> None:
    from tool_lm.distill import stage16 as S16

    m = json.loads(MAN.read_text())
    assert S16.sha(TEST) == m["test_sha256"] and S16.sha(PREREG) == m["prereg_sha256"], "test or prereg changed"


# ---------------------------------------------------------------- the pretrained student
class Small:
    """Qwen2.5-0.5B-Instruct (4-bit) with LoRA layers; greedy decoding."""

    def __init__(self, seed: int, adapter: Path | None = None) -> None:
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.tuner.utils import linear_to_lora_layers

        mx.random.seed(seed)
        mx.set_cache_limit(512 * 1024 * 1024)  # batches vary in length; an unbounded cache pushed a 16 GB machine into swap
        self.mx, self.seed = mx, seed
        self.model, self.tok = load(SMALL)
        self.model.freeze()
        linear_to_lora_layers(self.model, CFG["num_layers"], {k: CFG[k] for k in ("rank", "scale", "dropout")})
        if adapter:
            self.model.load_weights(str(adapter), strict=False)
        self.model.eval()

    def prompt(self, text: str) -> list[int]:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text[:200]}]
        return self.tok.encode(self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False), add_special_tokens=False)

    def predict(self, texts: list[str], batch: int = 16) -> list[str]:
        from mlx_lm import batch_generate

        out: list[str] = []
        for i in range(0, len(texts), batch):
            gen = batch_generate(self.model, self.tok, [self.prompt(t) for t in texts[i : i + batch]], max_tokens=80).texts
            out += [(g.strip().splitlines() or [""])[0].strip() for g in gen]
        self.mx.clear_cache()
        return out

    def fit(self, train: list[dict], vh: list[dict], d: Path, epochs: int) -> dict[str, Any]:
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx.utils import tree_flatten

        from tool_lm.distill import stage16 as S16

        mx, d = self.mx, Path(d)
        d.mkdir(parents=True, exist_ok=True)
        eos = self.tok.encode("<|im_end|>", add_special_tokens=False)
        data = [(len(p := self.prompt(r["input"])), p + self.tok.encode(r["target"], add_special_tokens=False) + eos) for r in train]
        steps = epochs * math.ceil(len(data) / CFG["batch"])
        lr = optim.join_schedules([optim.linear_schedule(0.0, CFG["lr"], CFG["warmup"]),
                                   optim.cosine_decay(CFG["lr"], max(1, steps - CFG["warmup"]))], [CFG["warmup"]])
        opt = optim.AdamW(learning_rate=lr, weight_decay=CFG["weight_decay"])

        def loss_fn(model, x, pos, tgt):  # vocabulary logits only where a target token is predicted (the prompt is not a target)
            h = model.model(x)
            h = h.reshape(-1, h.shape[-1])[pos]
            return nn.losses.cross_entropy(model.model.embed_tokens.as_linear(h).astype(mx.float32), tgt).mean()

        step_fn = nn.value_and_grad(self.model, loss_fn)
        rng, best, hist, t0 = random.Random(self.seed), (-1.0, -1), [], time.time()
        for ep in range(1, epochs + 1):
            self.model.train()
            order = list(range(len(data)))
            rng.shuffle(order)
            chunks = [sorted(order[i : i + 256], key=lambda j: len(data[j][1])) for i in range(0, len(order), 256)]
            batches = [c[i : i + CFG["batch"]] for c in chunks for i in range(0, len(c), CFG["batch"])]
            rng.shuffle(batches)
            tot = 0.0
            for b in batches:
                rs = [data[j] for j in b]
                n = max(len(ids) for _, ids in rs) - 1
                x = mx.array([ids[:-1] + [eos[0]] * (n - len(ids) + 1) for _, ids in rs])
                pos = mx.array([i * n + k - 1 for i, (p, ids) in enumerate(rs) for k in range(p, len(ids))])
                l, g = step_fn(self.model, x, pos, mx.array([ids[k] for p, ids in rs for k in range(p, len(ids))]))
                g, _ = optim.clip_grad_norm(g, CFG["clip"])
                opt.update(self.model, g)
                mx.eval(self.model.trainable_parameters(), opt.state, l)
                tot += l.item()
            self.model.eval()
            mv, _ = S16.score([r["target"] for r in vh], self.predict([r["input"] for r in vh]))
            hist.append({"epoch": ep, "loss": round(tot / len(batches), 4), "val_hard_exact": mv["exact"], "val_hard_tool": mv["tool_acc"],
                         "valid_json": mv["valid_json"], "s": round(time.time() - t0, 1)})
            print(d.name, json.dumps(hist[-1]), flush=True)
            if mv["exact"] > best[0]:
                best = (mv["exact"], ep)
                mx.save_safetensors(str(d / "best.safetensors"), dict(tree_flatten(self.model.trainable_parameters())))
        return {"rows": len(data), "history": hist, "best_epoch": best[1], "val_hard_exact": best[0], "fit_s": round(time.time() - t0, 1), "config": CFG}


def cmd_smoke() -> None:
    from tool_lm.distill import stage18 as S18

    d = OUT / "smoke"
    tr = random.Random(0).sample(train_rows(N_TEACHER), 320)
    res = Small(0).fit(tr, rows(S18.VH)[:48], d, 1)
    a = Small(0, d / "best.safetensors").predict([r["input"] for r in rows(S18.VH)[:4]])
    print(json.dumps(res), *a, sep="\n")


def cmd_train() -> None:
    from tool_lm.distill import stage18 as S18

    check()
    vh = rows(S18.VH)
    for seed in SEEDS:  # seed 42 of both arms first
        for arm, n in FT_ARMS.items():
            d = OUT / "arms" / f"{arm}_s{seed}"
            if (d / "result.json").exists():
                continue
            res = Small(seed).fit(train_rows(n), vh, d, CFG["epochs"])
            (d / "result.json").write_text(json.dumps({"arm": arm, "seed": seed, **res}, indent=2))


# ---------------------------------------------------------------- scoring
def cmd_score() -> None:
    from tool_lm.distill import stage16 as S16
    from tool_lm.distill import stage20 as E
    from tool_lm.distill import t2_teacher as T

    check()
    test = rows(TEST)
    texts = [r["input"] for r in test]
    pd = OUT / "preds"
    lat = json.loads((OUT / "latency.json").read_text()) if (OUT / "latency.json").exists() else {}

    def run(name: str, make) -> None:
        p = pd / f"{name}.jsonl"
        if p.exists():
            return
        predict = make()
        check()
        t0 = time.time()
        preds = predict(texts)
        batch_ms = 1000 * (time.time() - t0) / len(texts)
        S16.write(p, [{**r, "pred": x} for r, x in zip(test, preds)])
        one = []  # one request at a time, on validation text
        for r in rows(OUT / "latency_inputs.jsonl")[:20]:
            t1 = time.time()
            predict([r["input"]])
            one.append(1000 * (time.time() - t1))
        lat[name] = {"ms_single_median": round(sorted(one)[len(one) // 2], 2), "ms_per_item_batched": round(batch_ms, 2)}
        (OUT / "latency.json").write_text(json.dumps(lat, indent=2))
        print("scored", name, lat[name], flush=True)

    def scratch(prefix: str):
        models = [E.load(Path(f"{prefix}_s{s}") / "best.pt") for s in SEEDS]
        ens = E.Ensemble(models, [0.0] * len(models))
        return lambda xs: ens.predict(xs, "avg_prob")

    def prompted(repo: str | None, td: str):
        T.TD = OUT / td
        T.TD.mkdir(parents=True, exist_ok=True)
        old = T.TEACHER
        T.TEACHER = repo or old
        lab = T.Labeler(T.Teacher(42), fewshot_seed=42)
        T.TEACHER = old

        def predict(xs: list[str]) -> list[str]:
            out: list[str] = []
            for i in range(0, len(xs), 4):
                out += [(x[0] or "") if x else "" for x in T.run_safe(lab.label, xs[i : i + 4], td)]
            return out
        return predict

    from tool_lm.distill import stage18 as S18
    S16.write(OUT / "latency_inputs.jsonl", rows(S18.VH)[:20])
    for name, prefix in SCRATCH.items():
        run(name, lambda prefix=prefix: scratch(prefix))
    for seed in SEEDS:
        for arm in FT_ARMS:
            run(f"{arm}_s{seed}", lambda arm=arm, seed=seed: Small(seed, OUT / "arms" / f"{arm}_s{seed}" / "best.safetensors").predict)
    run("small_prompt", lambda: prompted(SMALL, "small_prompt"))
    run("teacher", lambda: prompted(None, "teacher"))


def boot_ci(a: list[bool], b: list[bool], seed: int = SEED) -> list[float]:
    r, n = random.Random(seed), len(a)
    d = [int(y) - int(x) for x, y in zip(a, b)]
    v = sorted(100 * sum(r.choices(d, k=n)) / n for _ in range(BOOT))
    return [round(v[int(0.025 * BOOT)], 2), round(v[int(0.975 * BOOT) - 1], 2)]


def verdict(ft: float, scratch: dict[str, float], ps: dict[str, float]) -> str:
    if all(ft > scratch[k] and ps[k] < 0.05 for k in scratch):
        return "GO"
    return "KILL" if any(ft <= v for v in scratch.values()) else "not conclusive"


def cmd_report() -> None:
    from tool_lm.distill import stage16 as S16

    check()
    test = rows(TEST)
    tool = [i for i, r in enumerate(test) if r["kind"] in TOOL_KINDS]
    lat = json.loads((OUT / "latency.json").read_text())
    rep: dict[str, Any] = {"n": len(test), "n_tool": len(tool), "manifest": json.loads(MAN.read_text()), "predictors": {}}
    ok: dict[str, list[bool]] = {}
    for p in sorted((OUT / "preds").glob("*.jsonl")):
        pr = rows(p)
        assert [x["input"] for x in pr] == [r["input"] for r in test]
        labs = [pred_label(x["pred"]) for x in pr]
        ok[p.stem] = [l == r["label"] for l, r in zip(labs, test)]
        per = {k: round(100 * mean(o for o, r in zip(ok[p.stem], test) if r["kind"] == k), 1) for k in QUOTA if any(r["kind"] == k for r in test)}
        rep["predictors"][p.stem] = {
            "label_acc": round(100 * mean(ok[p.stem]), 2), "macro_acc": round(mean(per.values()), 2),
            "tool_acc": round(100 * mean(ok[p.stem][i] for i in tool), 2),
            "refused_tool_items": sum((labs[i] or "").startswith("abstain") for i in tool),
            "parsed": round(100 * mean(l is not None for l in labs), 2), "per_kind": per, "latency": lat.get(p.stem),
            "confusion": {f"{a} -> {b}": c for (a, b), c in Counter((r["kind"], str(l)) for r, l in zip(test, labs)).most_common()}}
    P = rep["predictors"]
    for arm in FT_ARMS:
        v = [P[f"{arm}_s{s}"]["label_acc"] for s in SEEDS]
        tr = [json.loads((OUT / "arms" / f"{arm}_s{s}" / "result.json").read_text()) for s in SEEDS]
        rep[arm] = {"mean": round(mean(v), 2), "sd": round(stdev(v), 2), "per_seed": v, "fit_s": [t["fit_s"] for t in tr],
                    "val_hard_exact": [t["val_hard_exact"] for t in tr], "best_epoch": [t["best_epoch"] for t in tr]}
    main = "ft_teacher_s42"
    rep["tests"] = {f"{main} vs {o}": {**S16.mcnemar(ok[o], ok[main]), "diff": round(P[main]["label_acc"] - P[o]["label_acc"], 2), "ci95": boot_ci(ok[o], ok[main])}
                    for o in ("scratch_teacher", "scratch_base", "ft_base_s42", "small_prompt", "teacher")}
    rep["tests"]["scratch_teacher vs scratch_base"] = S16.mcnemar(ok["scratch_base"], ok["scratch_teacher"])
    rep["verdict"] = verdict(P[main]["label_acc"], {k: P[k]["label_acc"] for k in SCRATCH}, {k: rep["tests"][f"{main} vs {k}"]["p"] for k in SCRATCH})
    (OUT / "report.json").write_text(json.dumps(rep, indent=2))
    L = ["# Stage 26: fine-tuned pretrained LM vs from-scratch student on human-written requests (CLINC150)", "",
         "Auto-written by `python -m tool_lm.distill.stage26 report`. Gold labels are rule proxies over CLINC150 intents.", "",
         f"- Test: {rep['n']} requests ({rep['n_tool']} need a tool), sha256 `{rep['manifest']['test_sha256']}`, kinds {rep['manifest']['by_kind']}.",
         f"- Primary verdict (rules in `prereg.json`): **{rep['verdict']}**", "",
         "| Predictor | Label acc | Macro | Acc on tool items | Refused tool items | Parsed | ms/request |", "|---|---|---|---|---|---|---|"]
    L += [f"| {k} | {v['label_acc']} | {v['macro_acc']} | {v['tool_acc']} | {v['refused_tool_items']}/{rep['n_tool']} | {v['parsed']} | {(v['latency'] or {}).get('ms_single_median')} |"
          for k, v in sorted(P.items(), key=lambda kv: -kv[1]["label_acc"])]
    L += ["", "| Kind | " + " | ".join(P) + " |", "|---|" + "---|" * len(P)]
    L += [f"| {k} | " + " | ".join(str(v["per_kind"].get(k)) for v in P.values()) + " |" for k in P[main]["per_kind"]]
    L += ["", "## Tests (McNemar fixed/broken for the first arm; 95% paired bootstrap CI)"] + [f"- {k}: {v}" for k, v in rep["tests"].items()]
    L += ["", "## Seeds and training"] + [f"- {a}: {rep[a]}" for a in FT_ARMS]
    L += ["", "## Caveats", "- Label level only: argument values are not scored, because CLINC has no slot labels for them.",
          "- CLINC requests are often paraphrases of a few seed phrases (e.g. nearly every volume request asks for 4), so items are not independent and the p-values are optimistic.",
          "- The rules drop requests they cannot label, so this is not a natural mix of traffic.", "- One pretrained model, one LoRA config, one task.", ""]
    (OUT / "RESULTS.md").write_text("\n".join(L))
    print("\n".join(L))


def main() -> None:
    cmds = {"preview": cmd_preview, "smoke": cmd_smoke, "prereg": cmd_prereg, "build": cmd_build, "train": cmd_train, "score": cmd_score, "report": cmd_report}
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=list(cmds))
    cmds[ap.parse_args().cmd]()


if __name__ == "__main__":
    main()
