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
