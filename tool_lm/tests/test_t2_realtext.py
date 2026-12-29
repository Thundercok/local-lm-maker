"""Stage 25 (tool_lm.distill.stage25): label rules, split sizes and disjointness, dev choice rules, bootstrap CI."""

import json

from tool_lm.distill import stage25 as S


def rec(i, utt, annot, intent="calendar_set", scenario="calendar"):
    return {"id": str(i), "utt": utt, "annot_utt": annot, "intent": intent, "scenario": scenario, "partition": "train"}


def test_day_word_extension():
    assert S.day_word("next sunday") == "sunday"
    assert S.day_word("tomorrow's") == "tomorrow"
    assert S.day_word("next week") is None
    assert S.day_word("monday and friday") is None  # two day words: ambiguous, left out
    cls, gold = S.map_row(rec(1, "remind me of the gym next sunday", "remind me of the [event_name : gym] [date : next sunday]"))
    assert cls == "set_reminder" and json.loads(gold)["args"] == {"day": "sunday", "text": "gym"}
    cls, gold = S.map_row(rec(2, "meeting with joe this friday", "[event_name : meeting with joe] [date : this friday]"))
    assert cls == "create_event" and json.loads(gold)["args"]["day"] == "friday"
    # stage 24 rules still win where they apply
    assert S.map_row(rec(3, "lunch with ana tomorrow", "[event_name : lunch with ana] [date : tomorrow]"))[0] == "create_event"
    assert S.map_row(rec(4, "add dentist", "add [event_name : dentist]"))[0] == "missing_calendar"
    assert S.map_row(rec(5, "what's on my calendar", "what's on my calendar", intent="calendar_query")) is None


def test_quotas_split_every_scarce_item_and_keep_oos_at_25_percent():
    dev, t2 = S.quotas({"create_event": 56, "set_reminder": 28, "missing_calendar": 146, "missing_volume": 89, "out_of_scope": 7000})
    assert dev["missing_volume"] + t2["missing_volume"] == 89
    for q in (dev, t2):
        assert abs(q["out_of_scope"] / sum(q.values()) - 0.25) < 0.01


def _records():
    out, i = [], 0
    for k in range(10):
        out.append(rec(i := i + 1, f"party {k} on monday", f"[event_name : party {k}] [date : monday]"))
        out.append(rec(i := i + 1, f"remind me to call {k} on friday", f"remind me to [event_name : call {k}] [date : friday]"))
        out.append(rec(i := i + 1, f"add appointment {k}", f"add [event_name : appointment {k}]"))
        out.append(rec(i := i + 1, f"volume up a bit {k}", f"volume up a bit {k}", intent="audio_volume_up", scenario="audio"))
        for sc in ("weather", "email", "news"):
            out.append(rec(i := i + 1, f"{sc} question {k}", f"{sc} question {k}", intent=f"{sc}_query", scenario=sc))
        out.append(rec(i := i + 1, f"what's on my calendar {k}", "x", intent="calendar_query"))
    return out


def test_split_and_pool_are_disjoint_and_deterministic():
    recs = _records()
    by = S.eligible(recs, {"1"}, set())
    assert "1" not in {r["massive_id"] for v in by.values() for r in v}
    dev, t2 = S.split(by)
    assert (dev, t2) == S.split(by)
    ids_d, ids_t = {r["massive_id"] for r in dev}, {r["massive_id"] for r in t2}
    assert not ids_d & ids_t
    used = ids_d | ids_t | {"1"}
    pool = S.pool_inputs(recs, used, {r["input"].lower() for r in dev + t2})
    assert not {r["massive_id"] for r in pool} & used
    assert set(pool[0]) == {"input", "massive_id", "scenario"}  # inputs only, no labels


def test_best_scale_breaks_ties_toward_no_change():
    assert S.best_scale({1.0: 50.0, 0.5: 50.0, 0.1: 40.0}) == 1.0
    assert S.best_scale({1.0: 50.0, 0.5: 52.0, 0.1: 52.0}) == 0.5


def test_boot_ci():
    a = [True, False] * 50
    assert S.boot_ci(a, a, n=200) == [0.0, 0.0]
    lo, hi = S.boot_ci([False] * 100, [True] * 30 + [False] * 70, n=500)
    assert lo > 0 and lo <= 30 <= hi


def test_metrics_counts_abstain_on_tool_items():
    items = [{"target": '{"tool":"create_event","args":{"day":"monday","title":"x"}}', "kind": "create_event"},
             {"target": '{"tool":"abstain","args":{"reason":"out_of_scope"}}', "kind": "out_of_scope"}]
    preds = ['{"tool":"abstain","args":{"reason":"missing_argument"}}', '{"tool":"abstain","args":{"reason":"out_of_scope"}}']
    m, ok = S.metrics(items, preds)
    assert ok == [False, True] and m["abstain_on_tool_items"] == 1 and m["abstain_rate"] == 100.0 and m["macro_label_acc"] == 50.0
