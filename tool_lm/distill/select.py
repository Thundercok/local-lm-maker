"""The "try" step: the student answers every teacher-labeled pool request (raw greedy); its mistakes become
training data. Also writes a random subset of the same size (control) so the selection effect is isolated.

Outputs in --out-dir: pool_scored.jsonl, errors.jsonl, random_matched.jsonl, select_stats.json.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from tool_lm.distill.spec import target_to_label
from tool_lm.generate import generate_one, load_checkpoint, select_device
from tool_lm.metrics import categorize_prediction


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = select_device(args.device)
    model, tok, _ = load_checkpoint(args.checkpoint, device)
    pool = [json.loads(l) for l in Path(args.pool).open() if l.strip()]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scored = []
    for r in pool:
        g = generate_one(model, tok, r["input"], device=device, max_new_tokens=160, temperature=0.0, constrain_json=False)
        scored.append({**r, "student_pred": g.raw_text, "student_correct": bool(categorize_prediction(g.raw_text, r["target"])[0])})
    errors = [r for r in scored if not r["student_correct"]]
    rand = random.Random(args.seed).sample(scored, len(errors))
    for name, rows in (("pool_scored", scored), ("errors", errors), ("random_matched", rand)):
        with (out / f"{name}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=True) + "\n")
    lab = lambda rs: dict(Counter(target_to_label(r["target"]) for r in rs).most_common())
    stats = {"checkpoint": args.checkpoint, "n_pool": len(scored), "n_errors": len(errors),
             "student_pool_accuracy_pct": round(100 * (len(scored) - len(errors)) / max(len(scored), 1), 2),
             "random_matched_errors_included": sum(not r["student_correct"] for r in rand),
             "errors_by_label": lab(errors)}
    (out / "select_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
