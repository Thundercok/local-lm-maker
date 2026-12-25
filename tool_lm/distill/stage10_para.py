"""Stage 10a: the teacher rewrites each hand-labelled boundary item with other verbs; the human label is kept.

"Human for the label, teacher for the variety." The teacher sees only the 90 boundary-set inputs.
Guards (stage-1 guards from teach.py, plus):
  - the request's named module (if any) must appear verbatim; no other module/file name from the set may appear;
  - missing/ambiguous rewrites must not gain a file path (teach.check_paraphrase) or a module name;
  - exact duplicates of val, test_id, test_ood, the fresh test or either held-out test are dropped (decontamination).
Prompt fixed in advance: teach.py's SYSTEM + BUCKET_HINT, plus "Use a different main verb in each rewrite.", k=6, temp 0.8.

  python -m tool_lm.distill.stage10_para --out runs/distill_s10_amplify/hand_para.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from tool_lm.distill.boundary_set import FILES, MODULES, build
from tool_lm.distill.linear import load_rows
from tool_lm.distill.stage3 import D
from tool_lm.distill.teach import BUCKET_HINT, SYSTEM, bucket_key, check_paraphrase, clean_line

VERB_RULE = " Use a different main verb in each rewrite."
PROMPTS = {"verb": VERB_RULE,  # stage 10 wording (default)
           "users": " Imagine {k} different developers typing it: change the main verb and the sentence shape every time."}
TESTS = [D / "val.jsonl", D / "test_id.jsonl", D / "test_ood.jsonl", Path("runs/distill_s5_spec/test_ood_fresh.frozen.jsonl"),
         Path("runs/distill_s8_heldout/test_boundary_heldout.frozen.jsonl"),
         Path("runs/distill_s9_power/test_boundary_heldout2.frozen.jsonl")]


def guard(src: str, cand: str, modules: tuple[str, ...] = MODULES, files: tuple[str, ...] = FILES) -> str | None:
    why = check_paraphrase(src, cand)
    if why:
        return why
    s, c = src.lower(), cand.lower()
    for m in modules:
        if m in s and m not in c:
            return "lost_module"
        if m not in s and m in c:
            return "new_module"
    for f in files:
        if f not in s and f in c:
            return "new_path"
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", default="mlx-community/Qwen3-8B-4bit")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompt", choices=sorted(PROMPTS), default="verb")
    ap.add_argument("--src", default=None, help="jsonl of labelled sources (default: the stage-7 boundary set)")
    ap.add_argument("--extra-modules", default="", help="comma-separated module names guarded like MODULES")
    ap.add_argument("--extra-files", default="", help="comma-separated file paths guarded like FILES")
    ap.add_argument("--also-held", default="", help="comma-separated extra test files to decontaminate against")
    args = ap.parse_args()
    rule = PROMPTS[args.prompt].format(k=args.k)
    mods = MODULES + tuple(x for x in args.extra_modules.split(",") if x)
    files = FILES + tuple(x for x in args.extra_files.split(",") if x)

    import mlx.core as mx
    from mlx_lm import batch_generate, load
    from mlx_lm.sample_utils import make_sampler

    src = load_rows(Path(args.src)) if args.src else build()
    tests = TESTS + [Path(x) for x in args.also_held.split(",") if x]
    held = {r["input"].strip().lower() for p in tests for r in load_rows(p)}
    seen = {r["input"].lower() for r in src}
    mx.random.seed(args.seed)
    model, tok = load(args.teacher)
    sampler = make_sampler(temp=args.temp, top_p=0.95)

    def encode(row: dict) -> list[int]:
        hint = BUCKET_HINT.get(bucket_key(row), BUCKET_HINT["route"])
        msgs = [{"role": "system", "content": SYSTEM.format(k=args.k, hint=hint) + rule},
                {"role": "user", "content": row["input"]}]
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        return tok.encode(text, add_special_tokens=False)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    prog_p, part_p, rej_p = out.with_name("hand_para_progress.jsonl"), out.with_name("hand_para.partial.jsonl"), out.with_name("hand_para_rejects.jsonl")
    progress = load_rows(prog_p) if prog_p.exists() else []
    done = {s for b in progress for s in b["sources"]}
    kept = load_rows(part_p) if part_p.exists() else []
    seen |= {r["input"].lower() for r in kept}
    reasons, gen, secs = Counter(), sum(b["gen_tokens"] for b in progress), sum(b["seconds"] for b in progress)
    for b in progress:
        reasons.update(b["reasons"])
    todo = [r for r in src if r["input"] not in done]
    for i in range(0, len(todo), args.batch):
        chunk, tb, bkept, rejects, breasons, bgen = todo[i : i + args.batch], time.time(), [], [], Counter(), 0
        resp = batch_generate(model, tok, [encode(r) for r in chunk], max_tokens=args.max_tokens, sampler=sampler)
        for row, text in zip(chunk, resp.texts):
            bgen += len(tok.encode(text, add_special_tokens=False))
            for line in text.splitlines():
                cand = clean_line(line)
                if not cand:
                    continue
                why = guard(row["input"], cand, mods, files)
                if why is None and cand.lower() in held:
                    why = "test_duplicate"
                elif why is None and cand.lower() in seen:
                    why = "duplicate"
                if why:
                    breasons[why] += 1
                    rejects.append({"source": row["input"], "cand": cand, "why": why})
                    continue
                seen.add(cand.lower())
                bkept.append({"input": cand, "target": row["target"], "boundary_label": row.get("boundary_label", row.get("label")),
                             "kind": row["kind"], "source": row["input"]})
        with part_p.open("a") as f:
            f.writelines(json.dumps(r, ensure_ascii=True) + "\n" for r in bkept)
        with rej_p.open("a") as f:
            f.writelines(json.dumps(r) + "\n" for r in rejects)
        b = {"sources": [r["input"] for r in chunk], "gen_tokens": bgen, "seconds": round(time.time() - tb, 1), "reasons": dict(breasons)}
        with prog_p.open("a") as f:
            f.write(json.dumps(b) + "\n")
        kept += bkept
        gen, secs = gen + bgen, secs + b["seconds"]
        reasons.update(breasons)
        print(f"[{len(done) + i + len(chunk)}/{len(src)}] kept {len(kept)}", flush=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=True) + "\n" for r in kept))
    stats = {"args": vars(args), "n_sources": len(src), "n_kept": len(kept), "reject_reasons": dict(reasons),
             "kept_by_kind": dict(Counter(r["kind"] for r in kept)), "teacher_generated_tokens": gen,
             "teacher_gpu_seconds": round(secs, 1)}
    out.with_name("hand_para_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
