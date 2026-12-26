"""Stage 12a: a stratified sample of the user's REAL RAT prompts, frozen (sha256) before any scoring.

Private data: reads RAT's routing log and sessions read-only; writes only under the git-ignored runs/distill_s12_real/.
Prints counts only, never prompt text. Uses real_sample.py's filters (drops text RAT or a paste wrote, prompts cut
by the log) and RAT's own secret_guard on prompts and previous replies.

Excluded: the 200 runs/real_v1 test prompts (already labelled by Claude in stage real_v1), exact duplicates (after
real_sample.key normalisation), and anything equal to an input in train/val/test_id/test_ood, the teacher paraphrases
and pools, the fresh test, held-out v1/v2/v3, the boundary set, the top-up and all teacher rewrites.
Strata (first match wins), so the sample is not dominated by one surface type:
  offered  word for word one of the numbered options in RAT's previous reply ("1", "option 2" style)  quota 25
  slash    starts with "/"                                                                              quota 15
  vi       non-ASCII (mostly Vietnamese)                                                                quota 30
  short    ASCII, <= 3 words                                                                            quota 30
  long     ASCII, >= 4 words                                                                            quota 50
A stratum short of its quota passes the rest to long, then short. No model is run here.

  python -m tool_lm.distill.stage12_sample --rat-repo ~/Documents/Github/recursive-agentic-tasking-harness
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from tool_lm.distill.real_sample import drop_reason, find_previous, key, norm, previous_replies, was_offered

OUT = Path("runs/distill_s12_real")
QUOTA = {"offered": 25, "slash": 15, "vi": 30, "short": 30, "long": 50}


def stratum(prompt: str, offered: bool) -> str:
    if offered:
        return "offered"
    if prompt.startswith("/"):
        return "slash"
    if not prompt.isascii():
        return "vi"
    return "short" if len(prompt.split()) <= 3 else "long"


def corpus_keys() -> set[str]:
    paths = ["tool_lm/data/splits_v2/*.jsonl", "runs/distill_s1_qwen3_8b/teacher/paraphrases.jsonl", "runs/distill_s2_try/explore/pool.jsonl",
             "runs/distill_s4_scale/teacher_all.jsonl", "runs/distill_s5_spec/pools_v2.jsonl", "runs/distill_s5_spec/test_ood_fresh.frozen.jsonl",
             "runs/distill_s8_heldout/*.jsonl", "runs/distill_s9_power/*.frozen.jsonl", "runs/distill_s10_amplify/hand_para.jsonl",
             "runs/distill_s11_replicate/*.jsonl", "runs/distill_s11_replicate/*/hand_para.jsonl", "runs/distill_s7_human/boundary_set.jsonl"]
    keys: set[str] = set()
    for pat in paths:
        for p in glob.glob(pat):
            for line in Path(p).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    keys.add(key(json.loads(line).get("input", "")))
    return keys


def collect(state_dir: Path, rat_repo: Path, reply_chars: int = 400, exclude_v1: bool = True) -> tuple[list[dict], list[dict], Counter, int]:
    """Every eligible distinct prompt (filters, exclusions, redaction), in log order."""
    sys.path.insert(0, str(rat_repo))
    from rat.secret_guard import find_secrets, redact

    rows = [json.loads(x) for x in (state_dir / "routing.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    v1 = list(csv.DictReader(open("runs/real_v1/to_label.csv", encoding="utf-8-sig")))
    v1_keys, v1_turns = {key(r["prompt"]) for r in v1}, {r["turn_id"] for r in v1}
    corp = corpus_keys()
    index = previous_replies(state_dir / "sessions")
    why: Counter = Counter()
    counts = Counter(key(r["prompt_snippet"]) for r in rows if drop_reason(r) is None)
    seen: set[str] = set()
    cands: list[dict] = []
    n_redacted = 0
    for r in rows:
        d = drop_reason(r)
        if d:
            why[d] += 1
            continue
        k = key(r["prompt_snippet"])
        if k in seen:
            why["duplicate"] += 1
            continue
        seen.add(k)
        if exclude_v1 and (k in v1_keys or r["turn_id"] in v1_turns):
            why["in_real_v1_test"] += 1
            continue
        if k in corp:
            why["in_train_pool_or_test"] += 1
            continue
        prev = find_previous(r, index)
        p = norm(r["prompt_snippet"])
        fs = find_secrets(p)
        if fs:
            n_redacted += 1
            p = redact(p, fs)
        tail = norm(prev or "")
        tail = redact(tail, find_secrets(tail))[-reply_chars:]
        cands.append({"turn_id": r["turn_id"], "timestamp": r["timestamp"], "prompt": p, "times_typed": counts[k],
                      "stratum": stratum(p, was_offered(r["prompt_snippet"], prev or "")),
                      "context": "unknown" if prev is None else "chat_start" if not tail else "found", "previous_reply_end": tail})
    return rows, cands, why, n_redacted


def select(cands: list[dict], seed: int) -> tuple[list[dict], dict]:
    """Stratified draw (QUOTA), shuffled and numbered 1..n."""
    rng = random.Random(seed)
    by = {s: [c for c in cands if c["stratum"] == s] for s in QUOTA}
    for s in by:
        rng.shuffle(by[s])
    take = {s: min(q, len(by[s])) for s, q in QUOTA.items()}
    spare = sum(QUOTA.values()) - sum(take.values())
    for s in ("long", "short", "vi"):
        extra = min(spare, len(by[s]) - take[s])
        take[s] += extra
        spare -= extra
    items = [c for s in QUOTA for c in by[s][: take[s]]]
    rng.shuffle(items)
    for i, it in enumerate(items, 1):
        it["n"] = i
    return items, take


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--state-dir", type=Path, default=Path.home() / ".local/state/rat")
    ap.add_argument("--rat-repo", type=Path, required=True)
    ap.add_argument("--reply-chars", type=int, default=400)
    ap.add_argument("--seed", type=int, default=12)
    args = ap.parse_args()
    frozen = OUT / "real_test.frozen.jsonl"
    if frozen.exists():
        raise SystemExit(f"{frozen} exists: the sample is frozen and never rebuilt")
    rows, cands, why, n_redacted = collect(args.state_dir, args.rat_repo, args.reply_chars)
    items, take = select(cands, args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items)
    frozen.write_text(text, encoding="utf-8")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    (OUT / "real_test.sha256").write_text(sha + "\n")
    (OUT / "frozen_at.txt").write_text(datetime.now(timezone.utc).isoformat() + "\n")
    stats = {"log_rows": len(rows), "log_from": rows[0]["timestamp"], "log_to": rows[-1]["timestamp"], "dropped": dict(why),
             "candidates": len(cands), "candidates_by_stratum": dict(Counter(c["stratum"] for c in cands)), "quota": QUOTA,
             "taken": take, "n": len(items), "prompts_with_secret_redacted": n_redacted,
             "context": dict(Counter(i["context"] for i in items)), "seed": args.seed, "sha256": sha}
    (OUT / "sample_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
