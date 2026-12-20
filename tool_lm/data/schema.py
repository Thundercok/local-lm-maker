"""Strict RAT front-door routing/command schema, canonical JSON formatting, and validation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

ACTIONS: tuple[str, ...] = ("route", "command", "abstain")
TIERS: tuple[str, ...] = ("light", "routine", "complex")
LANES: tuple[str, ...] = ("local", "cheap", "cloud", "escalate")
ABSTAIN_REASONS: tuple[str, ...] = (
    "missing_argument",
    "ambiguous_request",
    "unsupported_task",
    "needs_cloud_tools",
)

# Unambiguous RAT slash commands grounded in rat/commands/table.py.
SLASH_COMMANDS: tuple[str, ...] = (
    "/status",
    "/diff",
    "/undo",
    "/review",
    "/commit",
    "/prdraft",
    "/health",
    "/trim",
    "/rewind",
    "/handoff",
    "/doctor",
    "/verify",
    "/quota",
    "/ps",
    "/log",
    "/history",
    "/cost",
    "/cancel",
    "/retry",
    "/new",
    "/clear",
    "/help",
    "/quit",
    "/open",
    "/f",
    "/pin",
    "/diet",
    "/allow",
    "/why",
    "/check",
)

# Human-readable mapping from compact schema lane names to RAT's rat/lanes.py concepts.
LANE_TO_RAT: dict[str, str] = {
    "local": "ollama",
    "cheap": "agy-cheap",
    "cloud": "agy-claude|agy-gemini|claude",
    "escalate": "escalate",
}

# Fixed canonical key ordering so targets have one unambiguous syntax.
SCHEMA_KEYS: tuple[str, ...] = ("action", "tier", "lane", "command", "reason")


@dataclass(frozen=True)
class ValidationResult:
    valid_json: bool
    valid_schema: bool
    parsed: dict[str, Any] | None
    error: str | None = None


def canonicalize_decision(
    action: str,
    tier: str,
    lane: str,
    command: str | None = None,
    reason: str | None = None,
) -> str:
    """Serialize a RAT routing/command decision with canonical key ordering and compact spacing."""
    payload = {
        "action": action,
        "tier": tier,
        "lane": lane,
        "command": command,
        "reason": reason,
    }
    text = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    res = validate_tool_call(text)
    if not res.valid_schema:
        raise ValueError(f"Canonical decision failed validation: {res.error} ({text})")
    return text


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"duplicate key: {k}")
        obj[k] = v
    return obj


def validate_tool_call(raw: str) -> ValidationResult:
    """Strictly parse and validate a raw model output string against the RAT decision schema."""
    text = raw.strip()
    if not text:
        return ValidationResult(False, False, None, "empty output")
    if text != raw:
        return ValidationResult(False, False, None, "unexpected surrounding whitespace")

    try:
        parsed = json.loads(raw, object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, ValueError) as exc:
        return ValidationResult(False, False, None, f"json error: {exc}")

    if not isinstance(parsed, dict):
        return ValidationResult(True, False, None, "top-level value must be an object")

    expected = set(SCHEMA_KEYS)
    actual = set(parsed.keys())
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        return ValidationResult(True, False, parsed, f"key mismatch: missing={missing}, extra={extra}")

    action = parsed["action"]
    tier = parsed["tier"]
    lane = parsed["lane"]
    command = parsed["command"]
    reason = parsed["reason"]

    if not isinstance(action, str) or action not in ACTIONS:
        return ValidationResult(True, False, parsed, f"invalid action: {action!r}")
    if not isinstance(tier, str) or tier not in TIERS:
        return ValidationResult(True, False, parsed, f"invalid tier: {tier!r}")
    if not isinstance(lane, str) or lane not in LANES:
        return ValidationResult(True, False, parsed, f"invalid lane: {lane!r}")
    if command is not None and (not isinstance(command, str) or command not in SLASH_COMMANDS):
        return ValidationResult(True, False, parsed, f"invalid command: {command!r}")
    if reason is not None and (not isinstance(reason, str) or reason not in ABSTAIN_REASONS):
        return ValidationResult(True, False, parsed, f"invalid reason: {reason!r}")

    # Cross-field consistency rules.
    if action == "command":
        if command is None:
            return ValidationResult(True, False, parsed, "command action requires non-null command")
        if reason is not None:
            return ValidationResult(True, False, parsed, "command action must have reason=null")
    elif action == "route":
        if command is not None:
            return ValidationResult(True, False, parsed, "route action must have command=null")
        if reason is not None:
            return ValidationResult(True, False, parsed, "route action must have reason=null")
    elif action == "abstain":
        if command is not None:
            return ValidationResult(True, False, parsed, "abstain action must have command=null")
        if reason is None:
            return ValidationResult(True, False, parsed, "abstain action requires non-null reason")
        if lane != "escalate":
            return ValidationResult(True, False, parsed, "abstain action requires lane='escalate'")

    return ValidationResult(True, True, parsed, None)
