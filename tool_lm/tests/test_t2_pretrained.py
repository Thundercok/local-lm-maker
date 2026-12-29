"""Stage 26 (tool_lm.distill.stage26): CLINC label rules, sampling, verdict rule."""

import pytest

from tool_lm.distill import stage26 as S


@pytest.mark.parametrize("intent,text,want", [
    ("timer", "set a seven minute timer", "set_timer"),
    ("timer", "i'm cooking an egg, timer for 3 mins", "set_timer"),
    ("timer", "could you start a timer for me", "abstain:missing_argument"),
    ("timer", "can you set a 30 second timer", None),
    ("timer", "how do i set a timer", None),
    ("change_volume", "boost volume to 4", "set_volume"),
    ("change_volume", "raise the volume", "abstain:missing_argument"),
    ("change_volume", "louder please", None),
    ("measurement_conversion", "how many kilos are in 150 pounds", "convert_units"),
    ("measurement_conversion", "help me convert kilos to pounds", "abstain:missing_argument"),
    ("measurement_conversion", "how do you convert kilos to pounds", None),
    ("measurement_conversion", "how many cups in a quart", None),
    ("reminder_update", "make a reminder to pay taxes on monday", "set_reminder"),
    ("reminder_update", "make a reminder to work out at the gym", "abstain:missing_argument"),
    ("reminder_update", "set reminder to prepare for my meeting at 10 am", None),
    ("calendar_update", "add farm trip to my calendar for friday", "create_event"),
    ("calendar_update", "clear my calendar for tomorrow", None),
    ("calendar_update", "add mom's birthday to my calendar on april 12", None),
    ("calendar_update", "add my dentist appointment to the calendar", "abstain:missing_argument"),
    ("schedule_meeting", "can you set up a meeting for 3:00 on wednesday", "create_event"),
    ("schedule_meeting", "reserve a meeting room for 5pm on friday", None),
    ("weather", "will it rain tomorrow", "abstain:out_of_scope"),
    ("oos", "how tall is the eiffel tower", "abstain:out_of_scope"),
    ("tell_joke", "tell me a joke", None),
])
def test_label_rules(intent, text, want):
    got = S.label(intent, text)
    assert (got and got[1]) == want


def test_candidates_drop_seen_inputs_and_repeats():
    raw = {"train": [["Set a 5 minute timer", "timer"], ["set a 5 minute timer", "timer"], ["set a 6 minute timer", "timer"]]}
    assert [r["input"] for r in S.candidates(raw, {"set a 6 minute timer"})["set_timer"]] == ["Set a 5 minute timer"]


def test_verdict_needs_a_significant_win_over_both_scratch_arms():
    assert S.verdict(80, {"a": 60, "b": 70}, {"a": 0.001, "b": 0.01}) == "GO"
    assert S.verdict(80, {"a": 60, "b": 79}, {"a": 0.001, "b": 0.6}) == "not conclusive"
    assert S.verdict(70, {"a": 60, "b": 70}, {"a": 0.001, "b": 1.0}) == "KILL"
