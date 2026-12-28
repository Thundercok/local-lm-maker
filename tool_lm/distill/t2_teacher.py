"""Stage 16 teacher jobs (Qwen3-8B-4bit, MLX). One GPU job at a time; batch <= 8; output saved after every batch.

  python -m tool_lm.distill.t2_teacher val        # teacher labels val (recipe step 4: teacher vs rules)
  python -m tool_lm.distill.t2_teacher para       # step 2: k=6 paraphrases of train sources, label kept
  python -m tool_lm.distill.t2_teacher new        # step 3: new requests per kind, labelled twice, kept when both agree
  python -m tool_lm.distill.t2_teacher rewrites   # step 6: 6 rewrites of each boundary item, rule label kept

The teacher never sees val/test labels; val/test/boundary inputs are read only to drop exact duplicates.
Seconds of generation per batch are summed into teacher/cost.json (GPU time).
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tool_lm.distill import t2_spec as S
from tool_lm.distill.stage16 import DATA, OUT, TEST, rows, write
from tool_lm.distill.teach import clean_line

TEACHER = "mlx-community/Qwen3-8B-4bit"
TD = OUT / "teacher"
MAX_CHARS = 2000
DAY_RE = re.compile(r"\b(" + "|".join(S.DAYS) + r")\b", re.I)
EXT_RE = re.compile(r"\b[\w-]+\.[a-z]{2,5}\b", re.I)
NUM_RE = re.compile(r"\d+(?:\.\d+)?")
TIME_RE = re.compile(r"\b\d{1,2}(?::\d\d)?\s?(?:am|pm)\b|\bnoon\b", re.I)


def _is_oom(e: BaseException | None) -> bool:
    while e is not None:  # mlx_lm's stats() can mask a Metal OOM with a ZeroDivisionError; look down the chain
        t = str(e)
        if "Insufficient Memory" in t or "OutOfMemory" in t or "out of memory" in t.lower():
            return True
        e = e.__context__ or e.__cause__
    return False


def _clear() -> None:
    import gc

    import mlx.core as mx

    gc.collect()
    (getattr(mx, "clear_cache", None) or mx.metal.clear_cache)()


def run_safe(fn: Any, items: list, tag: str) -> list:
    """fn(items) -> one output per item. On a Metal OOM: retry the batch in pieces of 2; a piece that still fails is
    skipped (None per item) and logged to oom_skips.jsonl."""
    try:
        return fn(items)
    except Exception as e:  # noqa: BLE001
        if not _is_oom(e):
            raise
    _clear()
    out: list = []
    for j in range(0, len(items), 2):
        sub = items[j:j + 2]
        try:
            out += fn(sub)
        except Exception as e:  # noqa: BLE001
            if not _is_oom(e):
                raise
            _clear()
            append(TD / "oom_skips.jsonl", [{"job": tag, "items": [str(x)[:200] for x in sub], "at": time.strftime("%Y-%m-%dT%H:%M:%S")}])
            out += [None] * len(sub)
    return out


def add_cost(key: str, secs: float) -> None:
    p = TD / "cost.json"
    c = json.loads(p.read_text()) if p.exists() else {}
    c[key] = round(c.get(key, 0) + secs, 1)
    p.write_text(json.dumps(c, indent=2))


EXTRA_HELD: list[Path] = []  # stage 19: also keep val_hard out of teacher data
PRIOR: set[str] = set()  # stage 19: inputs of an earlier teacher pool, never repeated


def held_out() -> set[str]:
    return {r["input"].strip().lower() for p in (DATA / "val.jsonl", TEST, DATA / "boundary.jsonl", *EXTRA_HELD) for r in rows(p)}


def specifics(text: str) -> set[str]:
    t = text.lower()
    return {*(m.group() for m in DAY_RE.finditer(t)), *(m.group() for m in EXT_RE.finditer(t)),
            *NUM_RE.findall(t), *(m.group().replace(" ", "") for m in TIME_RE.finditer(t))}


def guard(src: dict[str, Any], cand: str) -> str | None:
    """Keep the label valid: every slot value verbatim, no new day/file/number/time, ASCII, 3..120 chars, not a copy."""
    if not (3 <= len(cand) <= 120):
        return "length"
    if not all(32 <= ord(c) < 127 for c in cand):
        return "non_ascii"
    if cand.lower() == src["input"].lower():
        return "copy"
    obj = json.loads(src["target"])
    if obj["tool"] != "abstain":
        if S.align(cand, obj["args"]) is None:
            return "lost_value"
    if specifics(cand) - specifics(src["input"]):
        return "new_specific"
    if not specifics(src["input"]) <= specifics(cand):
        return "lost_specific"
    return None


HINT = {
    "tool": "Keep every name, file, folder, number, day and time exactly as written; do not add or drop any detail.",
    "missing_argument": "The request deliberately leaves out a needed detail. Keep it missing: do NOT add any file, number, day, time or name.",
    "ambiguous_request": "The request is deliberately vague. Keep it exactly as vague: do NOT add specifics.",
    "out_of_scope": "The request asks for something a local file/calendar/timer assistant cannot do. Keep the same task and names.",
}
PARA_SYS = ("You rewrite short requests that a user types to a local desktop assistant. Write {k} different ways a real user "
            "might type the same request: vary wording, word order, politeness and terseness. Keep the meaning identical. {hint}"
            "{extra} Output one rewrite per line, no numbering, no quotes, nothing else.")


def hint_of(row: dict[str, Any]) -> str:
    o = json.loads(row["target"])
    return HINT[o["args"]["reason"]] if o["tool"] == "abstain" else HINT["tool"]


class Teacher:
    def __init__(self, seed: int) -> None:
        import mlx.core as mx
        from mlx_lm import load

        mx.random.seed(seed)
        self.mx = mx
        self.model, self.tok = load(TEACHER)

    def chat(self, system: str, user: str) -> list[int]:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user[:MAX_CHARS]}]
        text = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        return self.tok.encode(text, add_special_tokens=False)

    def gen(self, prompts: list[list[int]], max_tokens: int, temp: float, caches: list | None = None) -> list[str]:
        from mlx_lm import batch_generate
        from mlx_lm.sample_utils import make_sampler

        kw = {"prompt_caches": caches} if caches is not None else {}
        sampler = make_sampler(temp=temp, top_p=0.95) if temp > 0 else None
        return batch_generate(self.model, self.tok, prompts, max_tokens=max_tokens, sampler=sampler, **kw).texts


class Labeler:
    """Spec + few-shot examples as a cached prefix; greedy JSON output."""

    def __init__(self, t: Teacher, fewshot_seed: int, per_label: int = 2) -> None:
        from mlx_lm.models.cache import make_prompt_cache

        self.t = t
        by: dict[str, list[dict]] = defaultdict(list)
        for r in rows(DATA / "train.jsonl"):
            by[S.label_of(json.loads(r["target"]))].append(r)
        rng = random.Random(fewshot_seed)
        ex = [x for lab in S.LABELS for x in rng.sample(by[lab], per_label)]
        rng.shuffle(ex)
        self.system = S.SPEC + "\n\nExamples:\n" + "\n".join(f"Request: {x['input']}\nJSON: {x['target']}" for x in ex)
        a, b = self._enc("aaaa"), self._enc("bbbb")
        n = 0
        while a[n] == b[n]:
            n += 1
        self.prefix = a[:n]
        self.cache = make_prompt_cache(t.model)
        t.model(t.mx.array(self.prefix)[None], cache=self.cache)
        t.mx.eval([c.state for c in self.cache])

    def _enc(self, req: str) -> list[int]:
        return self.t.chat(self.system, f"Request: {req[:MAX_CHARS]}\nJSON:")

    def label(self, reqs: list[str]) -> list[tuple[str | None, str]]:
        suf = [self._enc(r)[len(self.prefix):] for r in reqs]
        texts = self.t.gen(suf, 80, 0.0, [copy.deepcopy(self.cache) for _ in reqs])
        out = []
        for x in texts:
            line = x.strip().splitlines()[0].strip().strip("`") if x.strip() else ""
            c = S.validate(line)
            out.append((S.canon(c.obj["tool"], c.obj["args"]) if c.valid_schema else None, x))
        return out


def resumable(name: str) -> tuple[Path, set[str]]:
    prog = TD / f"{name}_progress.jsonl"
    done = {s for b in (rows(prog) if prog.exists() else []) for s in b["keys"]}
    return prog, done


def log_batch(prog: Path, keys: list[str], secs: float, extra: dict | None = None) -> None:
    with prog.open("a") as f:
        f.write(json.dumps({"keys": keys, "seconds": round(secs, 2), **(extra or {})}) + "\n")


def append(p: Path, rs: list[dict]) -> None:
    with p.open("a") as f:
        f.writelines(json.dumps(r, ensure_ascii=True) + "\n" for r in rs)


# ---------------------------------------------------------------- jobs
def job_val(batch: int, seed: int, split: str = "val") -> None:
    """Teacher labels val (step 4), or the frozen test once (`test`: teacher ceiling, scored like an arm)."""
    t = Teacher(seed)
    lab = Labeler(t, fewshot_seed=42)
    prog, done = resumable(split)
    outp = TD / f"{split}_labels.jsonl"
    todo = [r for r in rows(DATA / "val.jsonl" if split == "val" else TEST) if r["input"] not in done]
    for i in range(0, len(todo), batch):
        ch, t0 = todo[i:i + batch], time.time()
        res = [x or (None, "") for x in run_safe(lab.label, [r["input"] for r in ch], split)]
        secs = time.time() - t0
        append(outp, [{"input": r["input"], "gold": r["target"], "kind": r["kind"], "teacher": l, "raw": raw} for r, (l, raw) in zip(ch, res)])
        log_batch(prog, [r["input"] for r in ch], secs)
        add_cost(f"{split}_label", secs)
        print(f"{split} {i + len(ch)}/{len(todo)}", flush=True)
    rs = rows(outp)
    acc = sum((r["teacher"] and json.loads(r["teacher"])) == json.loads(r["gold"]) for r in rs) / len(rs)
    print(f"teacher exact on {split}: {100 * acc:.2f}")


def _para_job(name: str, sources: list[dict], k: int, batch: int, temp: float, seed: int, extra: str, outname: str) -> None:
    t = Teacher(seed)
    held = held_out()
    prog, done = resumable(name)
    outp, rejp = TD / outname, TD / f"{name}_rejects.jsonl"
    seen = {r["input"].lower() for r in rows(DATA / "train.jsonl")} | {r["input"].lower() for r in (rows(outp) if outp.exists() else [])} | PRIOR
    todo = [r for r in sources if r["input"] not in done]
    for i in range(0, len(todo), batch):
        ch, t0 = todo[i:i + batch], time.time()
        texts = [x or "" for x in run_safe(lambda ps: t.gen(ps, 220, temp), [t.chat(PARA_SYS.format(k=k, hint=hint_of(r), extra=extra), r["input"]) for r in ch], name)]
        secs = time.time() - t0
        kept, rej, why_c = [], [], Counter()
        for r, x in zip(ch, texts):
            for line in x.splitlines():
                c = clean_line(line)
                if not c:
                    continue
                why = guard(r, c)
                if why is None and c.lower() in held:
                    why = "held_out_duplicate"
                elif why is None and c.lower() in seen:
                    why = "duplicate"
                if why:
                    why_c[why] += 1
                    rej.append({"source": r["input"], "cand": c, "why": why})
                    continue
                seen.add(c.lower())
                kept.append({"input": c, "target": r["target"], "kind": r["kind"], "source": r["input"], "origin": name})
        append(outp, kept)
        append(rejp, rej)
        log_batch(prog, [r["input"] for r in ch], secs, {"kept": len(kept), "reasons": dict(why_c)})
        add_cost(name, secs)
        print(f"{name} {i + len(ch)}/{len(todo)} +{len(kept)}", flush=True)


def job_para(n_sources: int, batch: int, seed: int, offset: int = 0, shuffle_seed: int | None = None) -> None:
    src = rows(DATA / "train.jsonl")
    random.Random(seed if shuffle_seed is None else shuffle_seed).shuffle(src)
    _para_job("para", src[offset:offset + n_sources], 6, batch, 0.8, seed, "", "para.jsonl")


def job_rewrites(batch: int, seed: int) -> None:
    _para_job("rewrites", rows(DATA / "boundary.jsonl"), 6, batch, 0.8, seed, " Use a different main verb in each rewrite.", "rewrites.jsonl")


NEW_DESC = {
    "open_file": "open a specific file (give a file name with an extension)",
    "search_files": "search their files for a topic, sometimes inside a named folder",
    "set_timer": "set a countdown timer for a number of minutes, sometimes with a label",
    "create_event": "add a calendar event with a title and a day (today, tomorrow or a weekday), sometimes a time",
    "set_reminder": "be reminded to do something on a day (today, tomorrow or a weekday), sometimes at a time",
    "create_note": "create a new note with a title, sometimes in a named folder",
    "open_app": "open an application by name",
    "set_volume": "set the sound volume to a number from 0 to 100",
    "move_file": "move a named file (with extension) into a named folder",
    "convert_units": "convert a number from one unit to another",
    "missing_argument": "use one of these tools (open a file, search files, timer, calendar event, reminder, note, open an app, volume, move a file, convert units) but leave out a needed detail (which file, how many minutes, which day, which folder, which unit)",
    "ambiguous_request": "do something vague where it is unclear which action is meant (e.g. 'do the usual', or only a date or a name)",
    "out_of_scope": "do something a local file/calendar/timer assistant cannot do (email, web search, shopping, calls, weather, booking travel)",
}
NEW_SYS = ("You write realistic requests that users type to a local desktop assistant. Write {k} different requests where the user "
           "wants to {desc}. Use varied wording and concrete, varied names. Output one request per line, no numbering, no quotes, nothing else.")


def job_new(per_kind_prompts: int, batch: int, seed: int, offset: int = 0) -> None:
    t = Teacher(seed)
    held = held_out()
    gp, done = resumable("new_gen")
    candp = TD / "new_candidates.jsonl"
    jobs = [f"{kind}#{j}" for kind in NEW_DESC for j in range(offset, offset + per_kind_prompts)]
    todo = [j for j in jobs if j not in done]
    seen = {r["input"].lower() for r in rows(DATA / "train.jsonl")} | {r["input"].lower() for r in (rows(candp) if candp.exists() else [])} | PRIOR
    for i in range(0, len(todo), batch):
        ch, t0 = todo[i:i + batch], time.time()
        texts = [x or "" for x in run_safe(lambda ps: t.gen(ps, 260, 0.9), [t.chat(NEW_SYS.format(k=8, desc=NEW_DESC[j.split("#")[0]]), f"Batch {j.split('#')[1]}: write 8 requests.") for j in ch], "new_gen")]
        secs = time.time() - t0
        cands = []
        for j, x in zip(ch, texts):
            for line in x.splitlines():
                c = clean_line(line)
                if 3 <= len(c) <= 120 and all(32 <= ord(z) < 127 for z in c) and c.lower() not in seen and c.lower() not in held:
                    seen.add(c.lower())
                    cands.append({"input": c, "asked": j.split("#")[0]})
        append(candp, cands)
        log_batch(gp, ch, secs, {"cands": len(cands)})
        add_cost("new_gen", secs)
        print(f"new_gen {i + len(ch)}/{len(todo)} +{len(cands)}", flush=True)
    # label twice with two different few-shot draws; keep when both agree (and values align for tool calls)
    cands = rows(candp)
    for tag, fs in (("A", 42), ("B", 7)):
        lab = Labeler(t, fewshot_seed=fs)
        lp, ldone = resumable(f"new_label{tag}")
        outp = TD / f"new_label{tag}.jsonl"
        todo2 = [c for c in cands if c["input"] not in ldone]
        for i in range(0, len(todo2), batch):
            ch, t0 = todo2[i:i + batch], time.time()
            res = [x or (None, "") for x in run_safe(lab.label, [c["input"] for c in ch], f"new_label{tag}")]
            secs = time.time() - t0
            append(outp, [{"input": c["input"], "asked": c["asked"], "label": l} for c, (l, _) in zip(ch, res)])
            log_batch(lp, [c["input"] for c in ch], secs)
            add_cost("new_label", secs)
            print(f"new_label{tag} {i + len(ch)}/{len(todo2)}", flush=True)
    A = {r["input"]: r for r in rows(TD / "new_labelA.jsonl")}
    B = {r["input"]: r["label"] for r in rows(TD / "new_labelB.jsonl")}
    kept, why = [], Counter()
    for inp, a in A.items():
        if a["label"] is None or B.get(inp) is None:
            why["unparsed"] += 1
        elif a["label"] != B[inp]:
            why["disagree"] += 1
        else:
            o = json.loads(a["label"])
            if o["tool"] != "abstain" and S.align(inp, o["args"]) is None:
                why["unaligned"] += 1
            else:
                kept.append({"input": inp, "target": a["label"], "kind": "teacher_new:" + S.label_of(o), "asked": a["asked"], "origin": "new"})
    write(TD / "new_kept.jsonl", kept)
    (TD / "new_stats.json").write_text(json.dumps({"candidates": len(cands), "kept": len(kept), "dropped": dict(why),
                                                   "kept_by_label": dict(Counter(S.label_of(json.loads(r["target"])) for r in kept))}, indent=2))
    print(f"new kept {len(kept)} / {len(cands)} {dict(why)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("job", choices=["val", "test", "para", "new", "rewrites"])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-sources", type=int, default=220)
    ap.add_argument("--per-kind", type=int, default=7, help="generation prompts per kind for `new` (8 requests each)")
    ap.add_argument("--out-dir", type=Path, default=None, help="write teacher files here instead of the stage 16 folder")
    ap.add_argument("--offset", type=int, default=0, help="para: skip this many shuffled sources; new: first prompt index")
    ap.add_argument("--shuffle-seed", type=int, default=None, help="para: source shuffle seed (default: --seed)")
    ap.add_argument("--prior-dir", type=Path, action="append", default=[], help="earlier teacher folder(s) whose inputs must not repeat")
    ap.add_argument("--extra-held", type=Path, action="append", default=[], help="more held-out files (e.g. val_hard)")
    a = ap.parse_args()
    assert a.batch <= 8, "batch <= 8 on the 16 GB M1"
    global TD
    if a.out_dir is not None:
        TD = a.out_dir
    EXTRA_HELD.extend(a.extra_held)
    for pd in a.prior_dir:
        PRIOR.update(r["input"].lower() for f in ("para.jsonl", "new_candidates.jsonl", "rewrites.jsonl") if (pd / f).exists() for r in rows(pd / f))
    TD.mkdir(parents=True, exist_ok=True)
    {"val": lambda: job_val(a.batch, a.seed), "test": lambda: job_val(a.batch, a.seed, "test"),
     "para": lambda: job_para(a.n_sources, a.batch, a.seed, a.offset, a.shuffle_seed),
     "new": lambda: job_new(a.per_kind, a.batch, a.seed, a.offset), "rewrites": lambda: job_rewrites(a.batch, a.seed)}[a.job]()


if __name__ == "__main__":
    main()
