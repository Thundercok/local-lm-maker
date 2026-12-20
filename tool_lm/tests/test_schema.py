"""Unit tests for the strict RAT front-door canonical JSON schema."""

import json

import pytest

from tool_lm.data.schema import (
    ABSTAIN_REASONS,
    SCHEMA_KEYS,
    SLASH_COMMANDS,
    canonicalize_decision,
    validate_tool_call,
)


def test_canonical_round_trip():
    cases = [
        ("route", "light", "local", None, None),
        ("route", "light", "cheap", None, None),
        ("route", "routine", "cloud", None, None),
        ("route", "complex", "cloud", None, None),
        ("command", "light", "local", "/status", None),
        ("command", "light", "local", "/diff", None),
        ("abstain", "light", "escalate", None, "missing_argument"),
        ("abstain", "routine", "escalate", None, "ambiguous_request"),
        ("abstain", "light", "escalate", None, "unsupported_task"),
        ("abstain", "complex", "escalate", None, "needs_cloud_tools"),
    ]
    for action, tier, lane, command, reason in cases:
        raw = canonicalize_decision(action, tier, lane, command=command, reason=reason)
        assert list(json.loads(raw).keys()) == list(SCHEMA_KEYS)
        res = validate_tool_call(raw)
        assert res.valid_json and res.valid_schema, res.error


def test_all_allowlisted_commands_and_reasons_valid():
    for cmd in SLASH_COMMANDS:
        raw = canonicalize_decision("command", "light", "local", command=cmd)
        assert validate_tool_call(raw).valid_schema
    for reason in ABSTAIN_REASONS:
        raw = canonicalize_decision("abstain", "routine", "escalate", reason=reason)
        assert validate_tool_call(raw).valid_schema


def test_rejects_malformed_and_cross_field_errors():
    bad = [
        "",
        ' {"action":"route","tier":"light","lane":"local","command":null,"reason":null}',
        '{"action":"route","tier":"light","lane":"local","command":null,"reason":null}\n',
        '{"action":"route","action":"route","tier":"light","lane":"local","command":null,"reason":null}',
        '{"action":"route","tier":"light","lane":"local","command":null}',
        '{"action":"route","tier":"light","lane":"local","command":"/status","reason":null}',
        '{"action":"route","tier":"light","lane":"local","command":null,"reason":"missing_argument"}',
        '{"action":"command","tier":"light","lane":"local","command":null,"reason":null}',
        '{"action":"command","tier":"light","lane":"local","command":"/unknown","reason":null}',
        '{"action":"abstain","tier":"light","lane":"local","command":null,"reason":"missing_argument"}',
        '{"action":"abstain","tier":"light","lane":"escalate","command":null,"reason":null}',
        '{"action":"abstain","tier":"light","lane":"escalate","command":null,"reason":"made_up"}',
    ]
    for raw in bad:
        res = validate_tool_call(raw)
        assert not res.valid_schema, f"Should have rejected: {raw!r}"


def test_canonicalize_raises_on_invalid():
    with pytest.raises(ValueError):
        canonicalize_decision("abstain", "light", "local", reason="missing_argument")
