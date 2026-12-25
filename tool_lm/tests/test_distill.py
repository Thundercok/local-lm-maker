from tool_lm.distill.teach import check_paraphrase, clean_line


def test_keeps_valid_paraphrase():
    assert check_paraphrase("remove dead import in src/config.py", "drop the unused import from src/config.py") is None


def test_rejects_lost_or_new_path():
    assert check_paraphrase("fix bug in src/db.py", "fix the bug in the database file") == "lost_path"
    assert check_paraphrase("edit the file", "edit src/app.py") == "new_path"
    assert check_paraphrase("read the module now", "open utils.py") == "new_path"


def test_rejects_copy_ascii_slash_length():
    assert check_paraphrase("show status", "Show Status") == "copy"
    assert check_paraphrase("show status", "show státus please") == "non_ascii"
    assert check_paraphrase("show status", "/status") == "slash"
    assert check_paraphrase("show status", "ok") == "length"


def test_clean_line_strips_numbering():
    assert clean_line('1. "close the app"') == "close the app"
    assert clean_line("- quit now") == "quit now"


def test_trailing_punctuation_not_part_of_path():
    assert check_paraphrase("fix typo in app/main.ts", "Please correct the typo in app/main.ts.") is None


def test_stage11_proportional_order_is_stratified_and_nested():
    from collections import Counter

    from tool_lm.distill.boundary_set import build
    from tool_lm.distill.stage11 import proportional_order

    rows = build()
    a, b = proportional_order(rows, seed=0), proportional_order(rows, seed=1)
    assert len(a) == 90 and {r["input"] for r in a} == {r["input"] for r in rows}
    assert [r["input"] for r in a] != [r["input"] for r in b]
    c = Counter(r["kind"] for r in a[:30])
    assert c["routine_module"] == 10 and c["routine_file"] == 2 and c["missing"] == 5


def test_heldout3_and_topup_shapes():
    from tool_lm.distill.heldout3 import build, build_topup, first_word

    v3, top = build(), build_topup()
    assert len(v3) == 80 and sum(r["part"] == "boundary" for r in v3) == 64
    assert len(top) == 20 and all(r["kind"] == "routine_file" for r in top)
    assert not {first_word(r["input"]) for r in top} & {first_word(r["input"]) for r in v3 if r["part"] == "boundary"}
