"""Build a student data dir: original train + teacher paraphrases; val/test copied unchanged."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="tool_lm/data/splits_v2")
    ap.add_argument("--teacher-file", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    src, out = Path(args.data_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    orig = [json.loads(l) for l in (src / "train.jsonl").open() if l.strip()]
    extra = [json.loads(l) for l in Path(args.teacher_file).open() if l.strip()]
    rows = [{"input": r["input"], "target": r["target"], "bucket": r.get("bucket"), "origin": r.get("origin", "orig")} for r in orig]
    rows += [{"input": r["input"], "target": r["target"], "bucket": r.get("bucket"), "origin": "teacher"} for r in extra]
    random.Random(args.seed).shuffle(rows)
    with (out / "train.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")
    for s in ("val", "test_id", "test_ood"):
        shutil.copyfile(src / f"{s}.jsonl", out / f"{s}.jsonl")
    (out / "mix_manifest.json").write_text(
        json.dumps({"base": str(src), "teacher_file": args.teacher_file, "n_orig": len(orig), "n_teacher": len(extra), "seed": args.seed}, indent=2)
    )
    print(f"train={len(rows)} (orig {len(orig)} + teacher {len(extra)}) -> {out}")


if __name__ == "__main__":
    main()
