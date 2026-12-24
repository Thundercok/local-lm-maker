"""Raw greedy eval that keeps every prediction, plus OOD scores on the audit's strict subset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tool_lm.eval import check_gates
from tool_lm.generate import generate_one, load_checkpoint, select_device
from tool_lm.metrics import compute_metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-dir", default="tool_lm/data/splits_v2")
    ap.add_argument("--audit", default=None, help="audit.json with strict_subset_idx")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = select_device(args.device)
    model, tok, _ = load_checkpoint(args.checkpoint, device)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res: dict = {"checkpoint": args.checkpoint, "device": str(device), "mode": "raw_greedy_unconstrained", "splits": {}, "gates": {}}
    for split in ("test_id", "test_ood"):
        rows = [json.loads(l) for l in (Path(args.data_dir) / f"{split}.jsonl").open() if l.strip()]
        recs = []
        for r in rows:
            g = generate_one(model, tok, r["input"], device=device, max_new_tokens=160, temperature=0.0, constrain_json=False)
            recs.append({"input": r["input"], "gold": r["target"], "pred": g.raw_text, "latency_ms": g.latency_ms, "mean_logprob": g.mean_logprob})
        m, _ = compute_metrics(recs)
        res["splits"][split] = m
        res["gates"][split] = check_gates(split, m)
        with (out / f"{split}_records.jsonl").open("w") as f:
            for x in recs:
                f.write(json.dumps(x, ensure_ascii=True) + "\n")
        if split == "test_ood" and args.audit:
            idx = json.loads(Path(args.audit).read_text())["strict_subset_idx"]
            if idx:
                ms, _ = compute_metrics([recs[i] for i in idx])
                res["splits"]["test_ood_strict"] = ms
        print(split, {k: m[k] for k in ("exact_match_pct", "command_accuracy_pct", "escalation_precision", "escalation_recall", "latency_median_ms")}, flush=True)
    if "test_ood_strict" in res["splits"]:
        s = res["splits"]["test_ood_strict"]
        print("test_ood_strict", s["n"], s["exact_match_pct"])
    (out / "score.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
