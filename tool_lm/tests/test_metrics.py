"""Unit tests for RAT routing/command metrics and eval gate checks."""

from tool_lm.data.schema import canonicalize_decision
from tool_lm.metrics import check_gates
from tool_lm.metrics import compute_metrics


def test_compute_metrics_perfect_and_errors():
    g_local = canonicalize_decision("route", "light", "local")
    g_cmd = canonicalize_decision("command", "light", "local", command="/status")
    g_abs = canonicalize_decision("abstain", "light", "escalate", reason="missing_argument")
    g_cloud = canonicalize_decision("route", "complex", "cloud")

    records = [
        {"input": "hi", "gold": g_local, "pred": g_local, "latency_ms": 10.0, "mean_logprob": -0.05},
        {"input": "status", "gold": g_cmd, "pred": g_cmd, "latency_ms": 12.0, "mean_logprob": -0.04},
        {"input": "open", "gold": g_abs, "pred": g_abs, "latency_ms": 11.0, "mean_logprob": -0.08},
        {"input": "refactor", "gold": g_cloud, "pred": g_cloud, "latency_ms": 15.0, "mean_logprob": -0.06},
    ]
    m, failures = compute_metrics(records)
    assert m["json_validity_pct"] == 100.0
    assert m["schema_validity_pct"] == 100.0
    assert m["tier_accuracy_pct"] == 100.0
    assert m["exact_match_pct"] == 100.0
    assert m["command_accuracy_pct"] == 100.0
    assert m["escalation_precision"] == 1.0
    assert m["escalation_recall"] == 1.0
    assert m["false_action_rate_pct"] == 0.0
    assert m["false_abstain_rate_pct"] == 0.0
    assert failures == []
    assert check_gates("test_id", m)["pass"] is True


def test_compute_metrics_catches_escalation_and_tier_errors():
    g_abs = canonicalize_decision("abstain", "light", "escalate", reason="missing_argument")
    g_local = canonicalize_decision("route", "light", "local")
    g_complex = canonicalize_decision("route", "complex", "cloud")
    p_routine = canonicalize_decision("route", "routine", "cloud")

    records = [
        {"input": "open", "gold": g_abs, "pred": g_local},          # false_action
        {"input": "hi", "gold": g_local, "pred": g_abs},            # false_abstain
        {"input": "refactor", "gold": g_complex, "pred": p_routine}, # wrong_tier
        {"input": "bad", "gold": g_local, "pred": "{broken"},       # invalid_json
    ]
    m, failures = compute_metrics(records)
    assert m["error_counts"] == {"false_action": 1, "false_abstain": 1, "wrong_tier": 1, "invalid_json": 1}
    assert m["escalation_precision"] == 0.0
    assert m["escalation_recall"] == 0.0
    assert m["false_action_rate_pct"] == 100.0
    assert m["false_abstain_rate_pct"] == 33.33
    assert len(failures) == 4
    assert check_gates("test_id", m)["pass"] is False
