"""Fixed, reproducible evaluation harness over test_id.jsonl and test_ood.jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tool_lm.generate import generate_one, load_checkpoint, select_device
from tool_lm.metrics import compute_metrics

# Approved eval gates for raw unconstrained outputs.
EVAL_GATES: dict[str, dict[str, float]] = {
    "test_id": {
        "schema_validity_pct": 99.0,
        "exact_match_pct": 95.0,
        "tier_accuracy_pct": 96.0,
        "escalation_precision": 0.90,
        "escalation_recall": 0.88,
    },
    "test_ood": {
        "schema_validity_pct": 95.0,
        "exact_match_pct": 85.0,
        "tier_accuracy_pct": 90.0,
        "escalation_precision": 0.90,
        "escalation_recall": 0.88,
    },
}


def check_gates(split_name: str, metrics: dict[str, Any]) -> dict[str, Any]:
    thresholds = EVAL_GATES.get(split_name, {})
    checks: dict[str, dict[str, Any]] = {}
    all_pass = True
    for key, target in thresholds.items():
        actual = float(metrics.get(key) or 0.0)
        passed = actual >= target
        if not passed:
            all_pass = False
        checks[key] = {"actual": actual, "target": target, "pass": passed}
    return {"pass": all_pass, "checks": checks}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def evaluate_split(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    *,
    device: Any,
    max_new_tokens: int = 160,
    constrain_json: bool = False,
    max_failures: int = 50,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    for row in rows:
        res = generate_one(
            model,
            tokenizer,
            row["input"],
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            constrain_json=constrain_json,
        )
        records.append(
            {
                "input": row["input"],
                "gold": row["target"],
                "pred": res.raw_text,
                "latency_ms": res.latency_ms,
                "mean_logprob": res.mean_logprob,
            }
        )
    return compute_metrics(records, max_failures=max_failures)


def _format_row(label: str, m: dict[str, Any]) -> str:
    return (
        f"{label:<22} | json={m['json_validity_pct']:5.1f}% | schema={m['schema_validity_pct']:5.1f}% | "
        f"tier={m['tier_accuracy_pct']:5.1f}% | exact={m['exact_match_pct']:5.1f}% | "
        f"esc_p={m['escalation_precision']:.3f} | esc_r={m['escalation_recall']:.3f} | "
        f"lat={m['latency_median_ms']}ms"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a tool_lm checkpoint on test_id and test_ood.")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--data-dir", type=str, default="tool_lm/data/splits")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--limit", type=int, default=0, help="Evaluate at most N items per split (0 = all).")
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--compare-constrained", action="store_true", help="Also run optional --constrain-json side-by-side.")
    args = p.parse_args()

    device = select_device(args.device)
    model, tokenizer, _ = load_checkpoint(args.checkpoint, device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {"checkpoint": args.checkpoint, "device": str(device), "splits": {}, "gates": {}}
    all_failures: list[dict[str, Any]] = []

    for split_name in ("test_id", "test_ood"):
        path = Path(args.data_dir) / f"{split_name}.jsonl"
        rows = _load_jsonl(path)
        if args.limit > 0:
            rows = rows[: args.limit]
        metrics_raw, failures_raw = evaluate_split(
            model,
            tokenizer,
            rows,
            device=device,
            max_new_tokens=args.max_new_tokens,
            constrain_json=False,
        )
        print(_format_row(f"{split_name} (raw)", metrics_raw))
        results["splits"][f"{split_name}_raw"] = metrics_raw
        results["gates"][split_name] = check_gates(split_name, metrics_raw)
        for f in failures_raw:
            if len(all_failures) < 50:
                all_failures.append({"split": split_name, "mode": "raw", **f})

        if args.compare_constrained:
            metrics_con, _ = evaluate_split(
                model,
                tokenizer,
                rows,
                device=device,
                max_new_tokens=args.max_new_tokens,
                constrain_json=True,
            )
            print(_format_row(f"{split_name} (constrained)", metrics_con))
            results["splits"][f"{split_name}_constrained"] = metrics_con

    (out_dir / "eval_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    with (out_dir / "failures.jsonl").open("w", encoding="utf-8") as ff:
        for item in all_failures:
            ff.write(json.dumps(item, ensure_ascii=True) + "\n")
    gate_summary = {k: v["pass"] for k, v in results["gates"].items()}
    print(f"Gates (raw): {gate_summary}")
    print(f"Saved metrics to {out_dir / 'eval_metrics.json'} and {len(all_failures)} failures to {out_dir / 'failures.jsonl'}")


if __name__ == "__main__":
    main()
