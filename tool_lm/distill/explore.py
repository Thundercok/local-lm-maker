"""Teacher writes NEW requests per label (different wording from train examples), then labels each one again
independently; a request is kept only when the second label agrees with the intended one (self-consistency).

The teacher sees only the spec and train examples. Exact duplicates of train/val/test inputs are dropped.
Writes pool.jsonl (input, target, intended_label) plus explore_stats.json.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

from tool_lm.distill.label import Labeler
from tool_lm.distill.spec import COMMANDS, LABELS, OTHER, label_to_target, target_to_label
from tool_lm.distill.teach import clean_line

GEN_SYSTEM = (
    "You invent realistic requests that users type into RAT, a terminal coding assistant. "
    "Target category: {desc}\n"
    "Here are a few existing examples of this category:\n{examples}\n"
    "Write {n} NEW requests of this exact category. Use different words, synonyms and sentence shapes than the examples; "
    "vary length, politeness and terseness. Invent new file paths, modules or topics when the category needs them. "
    "Do not write slash commands. One request per line, no numbering, no quotes, nothing else."
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default="tool_lm/data/splits_v2")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--teacher", default="mlx-community/Qwen3-8B-4bit")
    ap.add_argument("--per-label", type=int, default=40, help="target kept requests per label")
    ap.add_argument("--n-per-call", type=int, default=10)
    ap.add_argument("--max-rounds", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude", action="append", default=[], help="jsonl of earlier pools; their inputs are not repeated")
    args = ap.parse_args()

    import mlx.core as mx
    from mlx_lm import batch_generate
    from mlx_lm.sample_utils import make_sampler

    data, out = Path(args.data_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    load = lambda s: [json.loads(l) for l in (data / f"{s}.jsonl").open() if l.strip()]
    train = load("train")
    taken = {r["input"].strip().lower() for s in ("train", "val", "test_id", "test_ood") for r in load(s)}
    for f in args.exclude:
        taken |= {json.loads(l)["input"].strip().lower() for l in Path(f).open() if l.strip()}
    by: dict[str, list[str]] = defaultdict(list)
    for r in train:
        if not r["input"].startswith("/"):
            by[target_to_label(r["target"])].append(r["input"])

    rng = random.Random(args.seed)
    mx.random.seed(args.seed)
    lab = Labeler(args.teacher, data / "train.jsonl")
    model, tok = lab.model, lab.tok
    sampler = make_sampler(temp=0.9, top_p=0.95)
    desc = {**{k: f"the user wants the built-in action: {v}" for k, v in COMMANDS.items()}, **OTHER}

    kept: dict[str, list[dict]] = defaultdict(list)
    seen = set(taken)
    reasons: Counter[str] = Counter()
    gen_tokens = 0
    label_calls = 0
    t0 = time.time()
    for rnd in range(args.max_rounds):
        need = [l for l in LABELS if len(kept[l]) < args.per_label]
        if not need:
            break
        cands: list[tuple[str, str]] = []
        for i in range(0, len(need), args.batch):
            chunk = need[i : i + args.batch]
            prompts = []
            for l in chunk:
                ex = "\n".join(rng.sample(by[l], min(4, len(by[l]))))
                msgs = [{"role": "system", "content": GEN_SYSTEM.format(desc=desc[l], examples=ex, n=args.n_per_call)},
                        {"role": "user", "content": "Write them now."}]
                text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
                prompts.append(tok.encode(text, add_special_tokens=False))
            resp = batch_generate(model, tok, prompts, max_tokens=24 * args.n_per_call, sampler=sampler)
            for l, text in zip(chunk, resp.texts):
                gen_tokens += len(tok.encode(text, add_special_tokens=False))
                for line in text.splitlines():
                    c = clean_line(line)
                    if not c:
                        continue
                    if not (3 <= len(c) <= 120) or not all(32 <= ord(ch) < 127 for ch in c) or c.startswith("/"):
                        reasons["format"] += 1
                        continue
                    if c.lower() in seen:
                        reasons["duplicate"] += 1
                        continue
                    seen.add(c.lower())
                    cands.append((l, c))
        for i in range(0, len(cands), 4):
            chunk = cands[i : i + 4]
            res = lab.label([c for _, c in chunk])
            label_calls += len(chunk)
            for (intended, c), (got, _raw) in zip(chunk, res):
                if got != intended:
                    reasons[f"disagree"] += 1
                    continue
                if len(kept[intended]) < args.per_label:
                    kept[intended].append({"input": c, "target": label_to_target(intended), "intended_label": intended})
        n_kept = sum(len(v) for v in kept.values())
        print(f"round {rnd}: candidates={len(cands)} kept_total={n_kept} labels_short={sum(len(kept[l]) < args.per_label for l in LABELS)} {time.time() - t0:.0f}s", flush=True)

    rows = [r for l in LABELS for r in kept[l]]
    with (out / "pool.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")
    stats = {"args": vars(args), "n_pool": len(rows), "per_label": {l: len(kept[l]) for l in LABELS}, "rejects": dict(reasons),
             "gen_tokens": gen_tokens, "label_calls": label_calls, "teacher_seconds": round(time.time() - t0, 1),
             "agreement_pct": round(100 * (label_calls - reasons["disagree"]) / max(label_calls, 1), 2)}
    (out / "explore_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "args"}, indent=2))


if __name__ == "__main__":
    main()
