"""Evaluation metrics and failure categorization for strict RAT front-door JSON decisions."""

from __future__ import annotations

import json
import statistics
from typing import Any

from tool_lm.data.schema import validate_tool_call


def categorize_prediction(raw_pred: str, gold_target: str) -> tuple[bool, str | None, dict[str, Any]]:
    """Classify a single prediction against its canonical gold JSON target.

    Returns ``(is_exact_match, error_category_or_none, details_dict)``.
    """
    gold = json.loads(gold_target)
    val = validate_tool_call(raw_pred)
    details: dict[str, Any] = {
        "valid_json": val.valid_json,
        "valid_schema": val.valid_schema,
        "gold_action": gold["action"],
        "pred_action": None,
        "gold_tier": gold["tier"],
        "pred_tier": None,
        "gold_lane": gold["lane"],
        "pred_lane": None,
        "gold_command": gold["command"],
        "pred_command": None,
        "gold_reason": gold["reason"],
        "pred_reason": None,
        "error": val.error,
    }
    if not val.valid_json:
        return False, "invalid_json", details
    if not val.valid_schema or val.parsed is None:
        return False, "wrong_schema", details

    pred = val.parsed
    details["pred_action"] = pred["action"]
    details["pred_tier"] = pred["tier"]
    details["pred_lane"] = pred["lane"]
    details["pred_command"] = pred["command"]
    details["pred_reason"] = pred["reason"]

    if gold["action"] == "abstain" and pred["action"] != "abstain":
        return False, "false_action", details
    if gold["action"] != "abstain" and pred["action"] == "abstain":
        return False, "false_abstain", details
    if pred["action"] != gold["action"]:
        return False, "wrong_action", details
    if pred["command"] != gold["command"]:
        return False, "wrong_command", details
    if pred["lane"] != gold["lane"]:
        return False, "wrong_lane", details
    if pred["tier"] != gold["tier"]:
        return False, "wrong_tier", details
    if pred["reason"] != gold["reason"]:
        return False, "wrong_reason", details
    return True, None, details


def compute_metrics(
    records: list[dict[str, Any]],
    *,
    max_failures: int = 50,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute RAT routing/command metrics plus categorized failure samples.

    Each record requires:
      - ``input`` (str)
      - ``gold`` (str, canonical JSON)
      - ``pred`` (str, raw decoded model output)
    Optional keys:
      - ``latency_ms`` (float)
      - ``mean_logprob`` (float)
    """
    n = len(records)
    if n == 0:
        raise ValueError("Cannot compute metrics on an empty record list.")

    n_valid_json = 0
    n_valid_schema = 0
    n_action_ok = 0
    n_tier_ok = 0
    n_lane_ok = 0
    n_cmd_gold = 0
    n_cmd_ok = 0
    n_exact = 0

    tp_esc = 0
    fp_esc = 0
    fn_esc = 0
    n_gold_esc = 0
    n_gold_non_esc = 0

    latencies: list[float] = []
    lp_correct: list[float] = []
    lp_incorrect: list[float] = []
    error_counts: dict[str, int] = {}
    failures: list[dict[str, Any]] = []

    for rec in records:
        exact, err_cat, d = categorize_prediction(rec["pred"], rec["gold"])
        if d["valid_json"]:
            n_valid_json += 1
        if d["valid_schema"]:
            n_valid_schema += 1
        if d["pred_action"] == d["gold_action"]:
            n_action_ok += 1
        if d["pred_tier"] == d["gold_tier"]:
            n_tier_ok += 1
        if d["pred_lane"] == d["gold_lane"]:
            n_lane_ok += 1
        if d["gold_action"] == "command":
            n_cmd_gold += 1
            if d["pred_action"] == "command" and d["pred_command"] == d["gold_command"]:
                n_cmd_ok += 1
        if exact:
            n_exact += 1

        gold_esc = d["gold_lane"] == "escalate" or d["gold_action"] == "abstain"
        pred_esc = d["pred_lane"] == "escalate" or d["pred_action"] == "abstain"
        if gold_esc:
            n_gold_esc += 1
            if pred_esc:
                tp_esc += 1
            elif d["valid_schema"]:
                fn_esc += 1
        else:
            n_gold_non_esc += 1
            if pred_esc:
                fp_esc += 1

        if "latency_ms" in rec and rec["latency_ms"] is not None:
            latencies.append(float(rec["latency_ms"]))
        if "mean_logprob" in rec and rec["mean_logprob"] is not None:
            if exact:
                lp_correct.append(float(rec["mean_logprob"]))
            else:
                lp_incorrect.append(float(rec["mean_logprob"]))

        if err_cat is not None:
            error_counts[err_cat] = error_counts.get(err_cat, 0) + 1
            if len(failures) < max_failures:
                failures.append(
                    {
                        "error_type": err_cat,
                        "input": rec.get("input", ""),
                        "gold": rec["gold"],
                        "pred": rec["pred"],
                        "detail": d["error"],
                    }
                )

    pred_esc_total = tp_esc + fp_esc
    esc_precision = tp_esc / pred_esc_total if pred_esc_total > 0 else 0.0
    esc_recall = tp_esc / n_gold_esc if n_gold_esc > 0 else 0.0
    esc_f1 = (
        2.0 * esc_precision * esc_recall / (esc_precision + esc_recall)
        if (esc_precision + esc_recall) > 0
        else 0.0
    )

    false_action_rate = (fn_esc / n_gold_esc * 100.0) if n_gold_esc > 0 else 0.0
    false_abstain_rate = (fp_esc / n_gold_non_esc * 100.0) if n_gold_non_esc > 0 else 0.0

    lat_sorted = sorted(latencies)
    med_lat = statistics.median(lat_sorted) if lat_sorted else None
    p95_lat = (
        lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))]
        if lat_sorted
        else None
    )

    metrics = {
        "n": n,
        "json_validity_pct": round(n_valid_json / n * 100.0, 2),
        "schema_validity_pct": round(n_valid_schema / n * 100.0, 2),
        "action_accuracy_pct": round(n_action_ok / n * 100.0, 2),
        "tier_accuracy_pct": round(n_tier_ok / n * 100.0, 2),
        "lane_accuracy_pct": round(n_lane_ok / n * 100.0, 2),
        "command_accuracy_pct": round(n_cmd_ok / n_cmd_gold * 100.0, 2) if n_cmd_gold > 0 else None,
        "exact_match_pct": round(n_exact / n * 100.0, 2),
        "escalation_precision": round(esc_precision, 4),
        "escalation_recall": round(esc_recall, 4),
        "escalation_f1": round(esc_f1, 4),
        "false_action_rate_pct": round(false_action_rate, 2),
        "false_abstain_rate_pct": round(false_abstain_rate, 2),
        "latency_median_ms": round(med_lat, 2) if med_lat is not None else None,
        "latency_p95_ms": round(p95_lat, 2) if p95_lat is not None else None,
        "mean_logprob_correct": round(statistics.fmean(lp_correct), 4) if lp_correct else None,
        "mean_logprob_incorrect": round(statistics.fmean(lp_incorrect), 4) if lp_incorrect else None,
        "error_counts": error_counts,
    }
    return metrics, failures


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
