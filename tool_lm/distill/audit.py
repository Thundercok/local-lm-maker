"""Leakage audit for teacher data, and a strict OOD subset that the teacher could not have covered.

"Novel OOD words" = words in test_ood inputs that never occur in the original train/val inputs.
The teacher never sees test data, so producing such a word is the intended effect (its English knowledge),
not leakage. To make that visible, the audit also reports a strict subset: OOD items none of whose novel
words appear anywhere in the teacher data. Scoring on that subset needs --eval-records (pred per OOD input).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

WORD = re.compile(r"[a-z][a-z'-]+")


def words(text: str) -> set[str]:
    return set(WORD.findall(text.lower()))


def load(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default="tool_lm/data/splits_v2")
    ap.add_argument("--teacher-file", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = Path(args.data_dir)
    base_vocab = set().union(*(words(r["input"]) for s in ("train", "val") for r in load(d / f"{s}.jsonl")))
    teacher = load(Path(args.teacher_file))
    teacher_vocab = set().union(*(words(r["input"]) for r in teacher))
    ood = load(d / "test_ood.jsonl")
    held_inputs = {r["input"].strip().lower() for s in ("val", "test_id", "test_ood") for r in load(d / f"{s}.jsonl")}

    novel = set().union(*(words(r["input"]) - base_vocab for r in ood))
    covered = novel & teacher_vocab
    strict_idx = [i for i, r in enumerate(ood) if not ((words(r["input"]) - base_vocab) & teacher_vocab)]
    no_novel_idx = [i for i, r in enumerate(ood) if not (words(r["input"]) - base_vocab)]
    res = {
        "n_teacher": len(teacher),
        "teacher_exact_held_out_inputs": sum(r["input"].strip().lower() in held_inputs for r in teacher),
        "novel_ood_words": len(novel),
        "novel_ood_words_in_teacher": len(covered),
        "novel_covered_sample": sorted(covered)[:60],
        "novel_uncovered_sample": sorted(novel - covered)[:60],
        "ood_items": len(ood),
        "ood_items_without_novel_words": len(no_novel_idx),
        "strict_subset_size": len(strict_idx),
        "strict_subset_idx": strict_idx,
    }
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "strict_subset_idx"}, indent=2))


if __name__ == "__main__":
    main()
