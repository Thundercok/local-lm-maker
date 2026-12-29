"""Stage 27 (tool_lm.distill.stage27): cluster split, OOS pick, label vote, verdict rule, statistics helpers."""

from tool_lm.distill import stage27 as S


def item(text, kind="out_of_scope", intent="oos", part="test"):
    return {"input": text, "kind": kind, "intent": intent, "partition": part, "label": "x"}


def test_clusters_link_near_duplicates_of_the_same_kind_only():
    xs = [item("set a five minute timer", "set_timer"), item("set a five minute timer please", "set_timer"),
          item("set a five minute timer please", "out_of_scope"), item("what is the capital of peru")]
    groups = S.clusters(xs)
    assert sorted(map(sorted, groups)) == [[0, 1], [2], [3]]


def test_split_sends_groups_near_the_old_test_to_dev_and_fresh_ones_to_test():
    old = [item("set a five minute timer", "set_timer")]
    by = {"set_timer": [item("set a five minute timer now", "set_timer"), item("timer for ten minutes", "set_timer")],
          "out_of_scope": [item("how tall is everest", part="train"), item("who wrote hamlet", part="oos_test")]}
    dev, test = S.split(by, old)
    d = {m["input"] for g in dev for m in g}
    t = {m["input"] for g in test for m in g}
    assert d == {"set a five minute timer now", "how tall is everest"}
    assert t == {"timer for ten minutes", "who wrote hamlet"}
    assert all("_old" not in m and m["cluster"].startswith("c") for g in dev + test for m in g)


def test_pick_takes_one_per_group_and_fills_from_oos_queries():
    groups = [[item(f"oos q {i} {'z' * i}", intent="oos")] for i in range(6)] + [[item("weather now", intent="weather"),
                                                                                    item("weather now please", intent="weather")]]
    out = S.pick(groups + [[item("set a timer", "missing_timer", "timer")]], 4, 0)
    oos = [r for r in out if r["kind"] == "out_of_scope"]
    assert len(oos) == 4 and sum(r["intent"] == "weather" for r in oos) == 1
    assert any(r["kind"] == "missing_timer" for r in out)


def test_label_vote_majority_then_ranked_fallback():
    assert S.label_vote(["a", "b", "a"], [1, 0, 2]) == 0
    assert S.label_vote(["a", "b", "c"], [2, 0, 1]) == 2
    assert S.label_vote([None, None, "a"], [0, 1, 2]) == 0
    assert S.vote_labels([["a", "x"], ["b", "y"], ["b", "z"]], [0, 1, 2]) == ["b", "x"]


def test_verdict_rules():
    assert S.verdict(80, 70, 0.01, 1.0, 50, 55) == "GO"
    assert S.verdict(80, 70, 0.01, 1.0, 40, 55) == "ITERATE"  # non-OOS collapse
    assert S.verdict(80, 70, 0.2, -1.0, 50, 55) == "ITERATE"
    assert S.verdict(80, 70, 0.01, 1.0, 50, 55, extra=False) == "ITERATE"
    assert S.verdict(70, 70, 0.01, 1.0, 50, 55) == "KILL"


def test_spearman_and_cluster_ci():
    assert S.spearman([1, 2, 3], [10, 20, 30]) == 1.0
    assert S.spearman([1, 2, 3], [3, 2, 1]) == -1.0
    a, b = [False] * 50 + [True] * 50, [True] * 100
    lo, hi = S.cluster_ci(a, b, [f"c{i // 2}" for i in range(100)], n=500)
    assert 30 < lo <= 50 <= hi < 70
