"""Draw a hand-labelling sheet from RAT's own routing log (real prompts, read-only, stays local).

Reads `routing.jsonl` (prompts, secrets already redacted by RAT) and `sessions/` (to show the reply each prompt
answered). Writes `to_label.csv` (label column empty), `pool.jsonl` (every other prompt, for the teacher) and
`stats.json` into --out-dir, which must be under the git-ignored `runs/`.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

SNIPPET_CHARS = 200  # RAT cuts logged prompts here, so a longer prompt is not fully known
MAX_GAP_S = 6 * 3600  # a chat row is written when its turn ends, which can be hours after routing

# Text RAT or a paste put there, not something the user typed.
_NOT_TYPED = re.compile(
    r"^\s*(?:Continue the same task from where you stopped|\[JOB [0-9a-f]+ finished|\[SUBCHAT\]|Reply with exactly this"
    r"|/(?:var/folders|Users|private|tmp)/)"
    r"|<pasted id=|\[pasted #|[━─]{2,}|^\s*[┃│]|· \d+k tok\b| ❯ "
)


_ADDED = re.compile(r"\s*\[Escalated from .*$", re.S)  # RAT appends its own note to a prompt it resends


def norm(text: str) -> str:
    return " ".join(_ADDED.sub("", text or "").split())


def key(text: str) -> str:
    return norm(text).casefold().rstrip(".!? ")


def drop_reason(row: dict) -> str | None:
    text = row["prompt_snippet"]
    if not text.strip():
        return "empty"
    if _NOT_TYPED.search(text):
        return "not_typed"
    if row["prompt_chars"] > SNIPPET_CHARS:
        return "cut_by_log"
    return None


def was_offered(prompt: str, reply: str) -> bool:
    """True when the prompt is, word for word, one of the numbered options in the reply's <ask> block."""
    bare = lambda t: key(re.sub(r"[`*]", "", t)).strip()
    asks = re.findall(r"<ask>(.*?)(?:</ask>|$)", reply or "", re.S)
    options = {bare(o) for a in asks for o in re.split(r"(?:^|\s)\d+\.\s", norm(a))[1:]}
    return bare(prompt) in options


def when(ts: str) -> float:
    return datetime.fromisoformat(ts).timestamp()


def previous_replies(sessions: Path) -> dict[str, list[tuple[float, str]]]:
    """Prompt key -> [(time the turn ended, reply of the turn before it in the same chat)]."""
    out: dict[str, list[tuple[float, str]]] = {}
    for path in sorted(sessions.glob("*/*.jsonl")):
        prev = ""
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                t = when(row["timestamp"])
            except (ValueError, KeyError, TypeError):
                continue
            out.setdefault(key(row.get("prompt") or ""), []).append((t, prev))
            prev = row.get("response") or ""
    return out


def find_previous(row: dict, index: dict[str, list[tuple[float, str]]]) -> str | None:
    """Reply before this prompt; "" when it opened the chat; None when the chat row was not found."""
    t = when(row["timestamp"])
    near = [(abs(ts - t), prev) for ts, prev in index.get(key(row["prompt_snippet"]), []) if abs(ts - t) <= MAX_GAP_S]
    return min(near, key=lambda x: x[0])[1] if near else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--state-dir", type=Path, default=Path.home() / ".local/state/rat")
    ap.add_argument("--rat-repo", type=Path, required=True, help="RAT checkout; its secret_guard redacts the replies")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--reply-chars", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    sheet = args.out_dir / "to_label.csv"
    if sheet.exists():
        raise SystemExit(f"{sheet} exists: it may hold hand labels, so it is never overwritten")
    sys.path.insert(0, str(args.rat_repo))
    from rat.secret_guard import find_secrets, redact

    lines = (args.state_dir / "routing.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(x) for x in lines if x.strip()]
    reasons = Counter(drop_reason(r) or "kept" for r in rows)
    kept = [r for r in rows if drop_reason(r) is None]
    counts = Counter(key(r["prompt_snippet"]) for r in kept)
    index = previous_replies(args.state_dir / "sessions")

    items = []
    seen: set[str] = set()
    for r in kept:
        k = key(r["prompt_snippet"])
        if k in seen:
            continue
        seen.add(k)
        prev = find_previous(r, index)
        tail = norm(prev or "")
        tail = redact(tail, find_secrets(tail))[-args.reply_chars :]
        items.append({"turn_id": r["turn_id"], "prompt": norm(r["prompt_snippet"]), "times_typed": counts[k],
                      "context": "unknown" if prev is None else "chat_start" if not tail else "found",
                      "previous_reply_end": tail,
                      "offered": was_offered(r["prompt_snippet"], prev or "")})

    random.Random(args.seed).shuffle(items)
    test, pool = items[: args.n], items[args.n :]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with sheet.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, ["n", "label", "needs_previous", "prompt", "previous_reply_end", "context", "times_typed", "offered", "turn_id"])
        w.writeheader()
        for i, it in enumerate(test, 1):
            w.writerow({"n": i, "label": "", "needs_previous": "", **it})
    with (args.out_dir / "pool.jsonl").open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(it, ensure_ascii=False) + "\n" for it in pool)
    stats = {"log_rows": len(rows), "rows": dict(reasons), "distinct_kept": len(items), "test": len(test), "pool": len(pool),
             "test_context": dict(Counter(i["context"] for i in test)), "all_context": dict(Counter(i["context"] for i in items)),
             "test_non_ascii": sum(not i["prompt"].isascii() for i in test), "test_offered": sum(i["offered"] for i in test), "seed": args.seed,
             "log_from": rows[0]["timestamp"], "log_to": rows[-1]["timestamp"]}
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
