import json

from tool_lm.distill import t2_spec as S


def test_generator_valid_aligned_and_template_disjoint():
    d = S.generate(seed=42, n_train=600, n_val=100, n_test=150)
    seen = set()
    for split, rows in d.items():
        for r in rows:
            assert S.validate(r["target"]).valid_schema
            o = json.loads(r["target"])
            if o["tool"] != "abstain":
                assert S.align(r["input"], o["args"]) is not None
            assert r["input"].lower() not in seen
            seen.add(r["input"].lower())
    tr = {S.first_word(r["input"]) for r in d["train"]}
    te = {S.first_word(r["input"]) for r in d["test"]}
    assert tr & te <= {"on", "tomorrow", "today"} | set(S.DAYS) | {t for s in S.TIMES.values() for t in s}


def test_value_pools_disjoint():
    for pool in (S.STEMS, S.FOLDERS, S.QUERIES, S.TITLES, S.APPS, S.TEXTS):
        assert not set(pool["train"]) & set(pool["test"])
        assert not set(pool["val"]) & set(pool["test"])


def test_validate_and_assemble():
    assert S.validate('{"tool":"set_timer","args":{"minutes":5}}').valid_schema
    assert not S.validate('{"tool":"set_timer","args":{"minutes":"5"}}').valid_schema
    assert not S.validate('{"tool":"move_file","args":{"path":"a.pdf"}}').valid_schema
    assert S.validate('{"tool":"move_file"').valid_json is False
    text = "move budget.pdf to Taxes"
    tags = S.align(text, {"path": "budget.pdf", "folder": "Taxes"})
    assert S.assemble("move_file", S.decode_spans(text, tags)) == S.canon("move_file", {"path": "budget.pdf", "folder": "Taxes"})
    t2 = "convert 3.5 km to miles"
    sp = S.decode_spans(t2, S.align(t2, {"value": 3.5, "from_unit": "km", "to_unit": "miles"}))
    assert json.loads(S.assemble("convert_units", sp))["args"]["value"] == 3.5


def test_boundary_items_and_scoring():
    from tool_lm.distill.stage16 import mcnemar, score

    b = S.boundary_items()
    assert len(b) == 30 and all(S.validate(r["target"]).valid_schema for r in b)
    g = [S.canon("set_timer", {"minutes": 5, "label": "tea"}), S.abstain("out_of_scope")]
    m, ex = score(g, [S.canon("set_timer", {"minutes": 5}), "not json"])
    assert ex == [False, False] and m["tool_acc"] == 50.0 and m["per_slot"] == 50.0 and m["valid_json"] == 50.0
    assert mcnemar([False] * 6, [True] * 6) == {"fixed": 6, "broken": 0, "p": 0.031}


def test_teacher_guard():
    from tool_lm.distill.t2_teacher import guard

    src = {"input": "move it to Archive", "target": S.abstain("missing_argument")}
    assert guard(src, "move it into Archive") is None
    assert guard(src, "move budget.pdf to Archive") == "new_specific"
    call = {"input": "set a timer for 10 minutes", "target": S.canon("set_timer", {"minutes": 10})}
    assert guard(call, "start a 10 minute timer") is None
    assert guard(call, "start a ten minute timer") == "lost_value"


def test_span_student_copies_unseen_values():
    from tool_lm.distill import t2_span as P

    d = S.generate(seed=1, n_train=400, n_val=60, n_test=10)
    st = P.SpanBiLSTM(seed=0, hid=32, epochs=4, patience=4).fit(d["train"], d["val"])
    out = st.predict(["move zz_unseen.pdf to Qqfolder", "do the usual"])
    assert all(S.validate(o).valid_json for o in out)
    assert st.n_params() > 0 and P.latency_ms(st, ["open budget.pdf"], 1) > 0


def test_rich_feats_window():
    from tool_lm.distill.t2_span import rich_feats

    f = rich_feats(["move", "a.pdf", "to", "Taxes"], 0)
    assert "w+3:taxes" in f and "w-3:<pad>" in f


def test_val_hard_disjoint_and_generator_unchanged():
    d = S.generate(seed=42, n_train=300, n_val=50, n_test=100)
    vh = S.generate_val_hard(seed=18, n=120, exclude={r["input"].lower() for s in d.values() for r in s})
    assert all(S.validate(r["target"]).valid_schema for r in vh)
    for D in (S.TPL, S.MISSING, S.OPT):
        for v in D.values():
            assert not set(v["vhard"]) & (set(v["test"]) | set(v["train"]))
    for pool in (S.STEMS, S.FOLDERS, S.QUERIES, S.TITLES, S.APPS, S.TEXTS, S.TIMES):
        assert not set(pool["vhard"]) & (set(pool["test"]) | set(pool["train"]) | set(pool["val"]))
    fw = lambda rs: {S.first_word(r["input"]) for r in rs}
    assert fw(vh) & fw(d["test"]) <= {"on", "tomorrow", "today"} | set(S.DAYS)


def test_stage19_nested_pool_and_arm_sizes():
    from tool_lm.distill import stage19 as B

    assert B.arm_sizes(5000) == [0, 170, 335, 670, 1340, 2680]
    assert B.arm_sizes(2500) == [0, 170, 335, 670, 1340, 2500]
    old = [{"input": f"o{i}"} for i in range(30)]
    new = [{"input": f"n{i}"} for i in range(20)]
    p1, p2 = B.ordered_pool(old, new), B.ordered_pool(old, new)
    assert p1 == p2 and len(p1) == 50 and {r["pool"] for r in p1} == {"s16", "s19"}
    assert {r["input"] for r in p1} == {r["input"] for r in old + new}


def test_stage20_vote_and_prob_average():
    import torch

    from tool_lm.distill import stage20 as E

    a, b = S.canon("open_app", {"app": "Notes"}), S.abstain("missing_argument")
    assert E.vote([a, b, a], [1, 0, 2]) == a
    assert E.vote([a, b, "x"], [1, 0, 2]) == b  # no majority -> best val_hard seed
    labels = list(S.LABELS)
    tags = ["O"] + [f"{p}-{s}" for s in S.SLOTS for p in "BI"]
    text = "open Notes"
    n = len(S.tokens(text))
    pc_good = torch.zeros(len(labels)); pc_good[labels.index("open_app")] = 0.6
    pc_bad = torch.zeros(len(labels)); pc_bad[labels.index("abstain:missing_argument")] = 0.9
    pt = torch.zeros(n, len(tags)); pt[0, 0] = 1; pt[1, tags.index("B-app")] = 1
    # one confident wrong seed is outvoted by two moderately right ones
    assert E.avg_decode(text, [(pc_good, pt), (pc_good, pt), (pc_bad, pt)], labels, tags) == a


def test_stage21_test_v2_disjoint_and_pool_extension():
    from tool_lm.distill import stage21 as X

    d = S.generate()
    v2 = S.generate_test_v2(n=120)
    fw = lambda rs: {S.first_word(r["input"]) for r in rs}
    assert not fw(v2) & (fw(d["train"]) | fw(d["test"]))
    assert all(json.loads(r["target"])["tool"] == "abstain" or S.align(r["input"], json.loads(r["target"])["args"]) for r in v2)
    assert X.arm_sizes(8000) == [2670, 5340, 8000] and X.arm_sizes(4000) == [2670, 4000] and X.arm_sizes(2670) == [2670]
    old = [{"input": f"o{i}"} for i in range(5)]
    new = [{"input": f"n{i}"} for i in range(7)]
    p = X.extended_pool(old, new)
    assert p[:5] == old and p == X.extended_pool(old, new) and {r["input"] for r in p[5:]} == {r["input"] for r in new}


def test_stage23_test_v3_disjoint_and_bootstrap():
    from tool_lm.distill import stage23 as Z

    d = S.generate()
    others = {"train": d["train"], "val": d["val"], "test": d["test"], "val_hard": S.generate_val_hard(n=300),
              "test_v2": S.generate_test_v2(n=400)}
    v3 = S.generate_test_v3(n=200)
    assert v3 == S.generate_test_v3(n=200)
    assert all(S.validate(r["target"]).valid_schema for r in v3)
    assert all(json.loads(r["target"])["tool"] == "abstain" or S.align(r["input"], json.loads(r["target"])["args"]) for r in v3)
    rep = Z.check_disjoint(v3, others, set())
    assert not rep["leading_words_shared"] and not rep["templates_shared"] and not rep["slot_values_shared"]
    assert not rep["numbers"]["minutes"] and not rep["numbers"]["value"]
    # a planted overlap is caught
    bad = Z.check_disjoint(v3, others, {v3[0]["input"].lower(), "open the vivaldi browser"})
    assert not bad["ok"] and bad["inputs_shared"] == [v3[0]["input"]] and "vivaldi" in bad["slot_values_in_other_inputs"]
    assert Z.lead("computer, unhide Tor") == "unhide" and Z.lead("um pen a note titled x") == "pen"
    a, b = [True] * 50 + [False] * 50, [True] * 60 + [False] * 40
    ci = Z.paired_bootstrap(a, b, n=2000)
    assert ci["diff"] == 10.0 and ci["lo"] <= 10.0 <= ci["hi"] and ci["lo"] > 0
    assert Z.paired_bootstrap(a, a, n=500) == {"diff": 0.0, "lo": 0.0, "hi": 0.0, "resamples": 500, "seed": 23}


def test_stage24_massive_rules_and_sampling():
    from tool_lm.distill import stage24 as M

    def rec(i, intent, scen, utt, annot):
        return {"id": str(i), "intent": intent, "scenario": scen, "utt": utt, "annot_utt": annot, "partition": "test"}

    ev = rec(1, "calendar_set", "calendar", "put meeting on friday", "put [event_name : meeting] on [date : friday]")
    rem = rec(2, "calendar_set", "calendar", "remind me to call mom tomorrow", "remind me to [event_name : call mom] [date : tomorrow]")
    miss = rec(3, "calendar_set", "calendar", "add gym to my calendar", "add [event_name : gym] to my calendar")
    vol = rec(4, "audio_volume_up", "audio", "turn up the volume", "turn up the volume")
    vol_n = rec(5, "audio_volume_up", "audio", "volume to 40", "volume to [change_amount : 40]")
    oos = rec(6, "weather_query", "weather", "is it raining", "is it raining")
    other = rec(7, "play_music", "play", "play jazz", "play [music_genre : jazz]")
    assert M.map_row(ev) == ("create_event", S.canon("create_event", {"title": "meeting", "day": "friday"}))
    assert M.map_row(rem)[0] == "set_reminder" and json.loads(M.map_row(rem)[1])["args"] == {"text": "call mom", "day": "tomorrow"}
    assert M.map_row(miss) == ("missing_calendar", S.abstain("missing_argument"))
    assert M.map_row(vol)[0] == "missing_volume" and M.map_row(vol_n) is None
    assert M.map_row(oos)[0] == "out_of_scope" and M.map_row(other) is None
    q = {"create_event": 1, "set_reminder": 1, "missing_calendar": 1, "missing_volume": 1, "out_of_scope": 1}
    s1 = M.sample([ev, rem, miss, vol, vol_n, oos, other], quota=q)
    assert s1 == M.sample([ev, rem, miss, vol, vol_n, oos, other], quota=q) and len(s1) == 5


def test_mcnemar_alpha_check_uses_unrounded_p():
    from tool_lm.distill.stage16 import exact_mcnemar_p, mcnemar

    # 42/25: exact p = 0.0498 is significant at 0.05, but the 2-significant-figure p in reports rounds to 0.05
    assert mcnemar([False] * 42 + [True] * 25, [True] * 42 + [False] * 25)["p"] == 0.05
    assert exact_mcnemar_p(42, 25) < 0.05
    assert exact_mcnemar_p(0, 0) == 1.0
