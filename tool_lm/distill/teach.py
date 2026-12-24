"""Stage 1 ("watch"): a local teacher LM paraphrases training requests; labels are inherited from the source.

The teacher only ever sees train.jsonl. val/test are read solely to drop exact-duplicate inputs (decontamination),
and the number dropped is reported.

Guards that keep inherited labels valid:
- slash commands ("/status") are not paraphrased;
- specifics are preserved exactly: every path-like token of the source must appear verbatim, and no new
  path-like token may appear (adding a file to "edit the file" would flip missing_argument to a valid route);
- output must be printable ASCII (the student's char tokenizer), 3..120 chars, not a copy of the source.

Every run writes paraphrases.jsonl, rejects.jsonl and teach_stats.json (teacher tokens, wall time) to --out-dir.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

PATH_RE = re.compile(r"[\w.-]*/[\w./-]+|\b[\w-]+\.(?:py|ts|tsx|js|rs|go|md|json|ya?ml|toml|sh|txt|cfg|ini|sql|java|c|h|cpp)\b")

BUCKET_HINT = {
    "abstain:missing_argument": "The request is deliberately missing a needed detail (which file, which target). Keep it exactly as vague: do NOT add any file name, path, target or detail.",
    "abstain:ambiguous_request": "The request is deliberately vague about what to change. Keep it exactly as vague: do NOT add specifics.",
    "abstain:unsupported_task": "The request asks for something outside a coding assistant. Keep the same task and any names.",
    "abstain:needs_cloud_tools": "The request needs internet or outside services. Keep that need explicit.",
    "command": "The request asks a coding-assistant terminal app to perform one built-in action. Keep exactly the same action.",
    "route": "The request is a programming question or a coding task. Keep the same task, size and technical terms.",
}

SYSTEM = (
    "You rewrite short requests that a user types into a terminal coding assistant. "
    "Write {k} different ways a real user might type the same request: vary wording, word order, politeness, "
    "terseness and synonyms. Keep the meaning identical. {hint} "
    "Copy every file path and code identifier exactly. Output one rewrite per line, no numbering, no quotes, nothing else."
)


def path_tokens(text: str) -> set[str]:
    return {t.rstrip(".,;:!?") for t in PATH_RE.findall(text)} - {""}


def bucket_key(row: dict[str, Any]) -> str:
    t = json.loads(row["target"])
    if t["action"] == "abstain":
        return f"abstain:{t['reason']}"
    return t["action"]


def check_paraphrase(src: str, cand: str) -> str | None:
    """Return a reject reason, or None if `cand` is an acceptable paraphrase of `src`."""
    if not (3 <= len(cand) <= 120):
        return "length"
    if not all(32 <= ord(c) < 127 for c in cand):
        return "non_ascii"
    if cand.lower() == src.lower():
        return "copy"
    if cand.startswith("/"):
        return "slash"
    sp, cp = path_tokens(src), path_tokens(cand)
    if not sp <= cp:
        return "lost_path"
    if cp - sp:
        return "new_path"
    return None


def clean_line(line: str) -> str:
    line = line.strip()
    line = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", line)
    return line.strip().strip('"').strip("'").strip()


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default="tool_lm/data/splits_v2")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--teacher", default="mlx-community/Qwen3-8B-4bit")
    ap.add_argument("--k", type=int, default=6, help="paraphrases requested per source")
    ap.add_argument("--limit", type=int, default=0, help="use at most N source rows (0 = all)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import mlx.core as mx
    from mlx_lm import batch_generate, load
    from mlx_lm.sample_utils import make_sampler

    data, out = Path(args.data_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train = load_jsonl(data / "train.jsonl")
    held_out = {r["input"].strip().lower() for s in ("val", "test_id", "test_ood") for r in load_jsonl(data / f"{s}.jsonl")}
    train_inputs = {r["input"].strip().lower() for r in train}

    sources = [r for r in train if not r["input"].startswith("/")]
    random.Random(args.seed).shuffle(sources)
    if args.limit:
        sources = sources[: args.limit]

    mx.random.seed(args.seed)
    model, tok = load(args.teacher)
    sampler = make_sampler(temp=args.temp, top_p=0.95)

    def encode(row: dict[str, Any]) -> list[int]:
        key = bucket_key(row)
        hint = BUCKET_HINT.get(key, BUCKET_HINT["route"])
        msgs = [
            {"role": "system", "content": SYSTEM.format(k=args.k, hint=hint)},
            {"role": "user", "content": row["input"]},
        ]
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        return tok.encode(text, add_special_tokens=False)

    # Outputs are appended after every batch; progress.jsonl records finished batches so a crashed run resumes
    # (sampling after a resume is not bit-identical to an uninterrupted run).
    para_p, rej_p, prog_p = out / "paraphrases.jsonl", out / "rejects.jsonl", out / "progress.jsonl"
    progress = load_jsonl(prog_p) if prog_p.exists() else []
    done_sources = {s for b in progress for s in b["sources"]}
    prior = load_jsonl(para_p) if para_p.exists() else []
    seen = set(train_inputs) | {r["input"].lower() for r in prior}
    todo = [r for r in sources if r["input"] not in done_sources]
    if done_sources:
        print(f"resuming: {len(done_sources)} sources done, {len(todo)} left", flush=True)

    t0 = time.time()
    session_tokens = 0
    for i in range(0, len(todo), args.batch):
        chunk = todo[i : i + args.batch]
        tb = time.time()
        prompts = [encode(r) for r in chunk]
        resp = batch_generate(model, tok, prompts, max_tokens=args.max_tokens, sampler=sampler)
        kept, rejects, reasons, gen = [], [], Counter(), 0
        for row, text in zip(chunk, resp.texts):
            gen += len(tok.encode(text, add_special_tokens=False))
            for line in text.splitlines():
                cand = clean_line(line)
                if not cand:
                    continue
                why = check_paraphrase(row["input"], cand)
                key = cand.lower()
                if why is None and key in held_out:
                    why = "held_out_duplicate"
                elif why is None and key in seen:
                    why = "duplicate"
                if why:
                    reasons[why] += 1
                    rejects.append({"source": row["input"], "cand": cand, "why": why})
                    continue
                seen.add(key)
                kept.append({"input": cand, "target": row["target"], "bucket": row.get("bucket"), "source": row["input"], "teacher": args.teacher})
        with para_p.open("a", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=True) + "\n" for r in kept)
        with rej_p.open("a", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=True) + "\n" for r in rejects)
        with prog_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"sources": [r["input"] for r in chunk], "prompt_tokens": sum(map(len, prompts)), "gen_tokens": gen,
                                "seconds": round(time.time() - tb, 2), "kept": len(kept), "reasons": dict(reasons)}) + "\n")
        session_tokens += gen
        el = time.time() - t0
        print(f"[{len(done_sources) + i + len(chunk)}/{len(sources)}] +{len(kept)} kept, {session_tokens / max(el, 1e-9):.1f} tok/s {el:.0f}s", flush=True)

    progress = load_jsonl(prog_p)
    kept_all = load_jsonl(para_p)
    reasons_all: Counter[str] = Counter()
    for b in progress:
        reasons_all.update(b["reasons"])
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        sha = None
    stats = {
        "args": vars(args),
        "git_sha": sha,
        "n_sources": sum(len(b["sources"]) for b in progress),
        "n_kept": len(kept_all),
        "reject_reasons": dict(reasons_all),
        "teacher_prompt_tokens": sum(b["prompt_tokens"] for b in progress),
        "teacher_generated_tokens": sum(b["gen_tokens"] for b in progress),
        "teacher_gpu_seconds": round(sum(b["seconds"] for b in progress), 1),
        "kept_by_bucket": dict(Counter(r["bucket"] for r in kept_all)),
    }
    (out / "teach_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
