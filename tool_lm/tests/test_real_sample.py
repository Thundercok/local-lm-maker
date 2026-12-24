from tool_lm.distill.real_sample import drop_reason, find_previous, key, was_offered


def _row(text, chars=None, ts="2026-12-20T10:00:00+00:00"):
    return {"prompt_snippet": text, "prompt_chars": len(text) if chars is None else chars, "timestamp": ts}


def test_only_typed_and_complete_prompts_are_kept():
    assert drop_reason(_row("Continue the same task from where you stopped. Do not redo finished steps.")) == "not_typed"
    assert drop_reason(_row("[JOB 45cf0f7b finished: exit 0 after 19.3 min]")) == "not_typed"
    assert drop_reason(_row("okay<pasted id=c91e67> text")) == "not_typed"
    assert drop_reason(_row("x" * 200, 450)) == "cut_by_log"
    for typed in ("continue", "/why barely working btw", "tiếp", "ok what;s next"):
        assert drop_reason(_row(typed)) is None


def test_previous_reply_is_the_nearest_in_time_and_missing_is_not_empty():
    base = 1_797_760_800.0  # 2026-12-20T10:00:00Z
    index = {key("Yes."): [(base + 60, "Push it?"), (base + 90_000, "Delete it?")], "hi": [(base, "")]}
    assert find_previous(_row("yes"), index) == "Push it?"
    assert find_previous(_row("hi"), index) == ""
    assert find_previous(_row("never logged"), index) is None


def test_rats_own_escalation_note_is_not_part_of_the_prompt():
    assert key("okay let's cont [Escalated from haiku: model asked: more files]") == "okay let's cont"


def test_offered_ignores_markup_and_needs_the_whole_option():
    reply = "Done.\n<ask>\nPush?\n1. Push `main` and the `v1` tag *\n2. Not yet\n</ask>"
    assert was_offered("Push main and the v1 tag", reply)
    assert not was_offered("Push main", reply)
    assert not was_offered("Done", reply)
