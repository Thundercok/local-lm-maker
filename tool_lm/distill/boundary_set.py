"""Stage-7 boundary set: hand-labelled requests at the teacher's weak boundaries (stands in for a human annotator).

Labels follow the data generator's rules (tool_lm/data/generate.py), NOT the teacher:
  route_routine     = ordinary work on ONE named module or file (tests, retries, timeout fix, wiring, nil/empty, logging)
  route_complex     = repo-wide, risky or investigative (refactor across, race/deadlock, architecture, migration, audit, latency)
  route_cheap       = tiny edit or read of ONE named file (typo, whitespace, docstring, comment, unused import, lint, format, show)
  missing_argument  = clear action + a generic noun for the target ("the function", "the notebook") but not which one
  ambiguous_request = vague verb + pronoun or vague phrase ("it", "that thing", "the mess from yesterday")
Module and file names are new: `leak_report` checks none of them occurs in train, val, test_ood, the frozen fresh
test, the stage-1 paraphrases or the teacher pools, and that no input duplicates one there.
Wording is new too, but the routine-on-module items target the same kinds of work the stage-6 post-hoc analysis
found the teacher getting wrong on the fresh test: the set was written after seeing that error pattern.

  python -m tool_lm.distill.boundary_set --out runs/distill_s7_human/boundary_set.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from tool_lm.distill.spec import label_to_target

MODULES = ("shipping estimator", "coupon engine", "geocoder client", "pdf exporter", "avatar resizer",
           "loyalty points calculator", "sitemap builder", "captcha checker", "timezone normalizer", "inventory syncer",
           "chat moderator", "receipt scanner", "barcode reader", "playlist shuffler", "weather fetcher")
FILES = ("svc/coupons.py", "lib/shipping/rates.py", "app/avatar_view.kt", "cmd/exporter/run.go", "crates/geo/lookup.rs",
         "tests/test_coupons.py", "jobs/nightly_sync.py", "ui/checkout_form.vue", "src/barcode.c", "tools/sitemap.rb",
         "tests/test_rates.py", "api/v3/receipts.py")

ROUTINE_MOD_T = ("make the {m} retry twice before giving up", "put a retry with backoff around the {m}",
                 "write more tests for the {m}", "bump test coverage on the {m} to 90 percent",
                 "connect the {m} to {f}", "plug the {m} into {f}", "figure out why the {m} sometimes gives back None",
                 "the {m} times out too early, lengthen the timeout and fix it", "add input checks to the {m}",
                 "have the {m} log failures rather than ignore them", "fix the off by one error in the {m}",
                 "make the {m} cope with an empty list", "add a unit test for the edge case in the {m}",
                 "add a config option to the {m}", "handle the missing key error in the {m}")
ROUTINE_FILE_T = ("teach {f} to read a --limit option", "make {f} skip blank rows", "write a test for the parse step in {f}",
                  "fix the broken assertion inside {f}", "run pytest against {f}", "add paging support to {f}")
COMPLEX_T = ("overhaul the {m} across every service that calls it", "hunt down the deadlock between the {m} and {f}",
             "redesign how the {m} fits into the whole system", "migrate the {m} to an async design across the codebase",
             "find the root cause of the intermittent crash in the {m}", "audit the {m} for security holes across the project",
             "cut memory use of the {m} everywhere it is used", "split the {m} out into a separate service",
             "investigate the latency regression in the {m}", "rethink the threading model of the {m} end to end",
             "debug the race condition in the {m}", "plan a zero downtime migration of the {m} data")
CHEAP_T = ("fix the typo in the header comment of {f}", "show me {f}", "drop the unused import in {f}", "reformat {f}",
           "add a short comment above the class in {f}", "trim the whitespace at line ends in {f}", "lint {f} and show warnings",
           "print {f}", "add a docstring to {f}", "remove trailing blank lines from {f}", "correct the spelling in {f}", "open {f}")
MISSING = ("add tests for the module", "rename the function", "remove the old script", "format the stylesheet",
           "run the linter on that file", "open the notebook", "fix the spelling in the document", "show me the class",
           "delete the helper file", "patch the endpoint", "lint the package", "write a docstring for the method",
           "revert the migration file", "inspect the component", "add retries to the service")
AMBIG = ("fix whatever is wrong there", "make it faster somehow", "clean up the mess from yesterday", "rework the bit you touched",
         "sort out the issue we saw", "improve that thing", "redo it the other way", "patch up what's broken",
         "tidy that up a little", "handle the leftover stuff", "adjust the part that's off", "deal with this properly",
         "make this work again", "fix the thing you mentioned", "touch up that section")


def build() -> list[dict]:
    rows: list[tuple[str, str, str]] = []  # (input, label, kind)
    # each routine-on-module template twice, with modules cycling so every module is used 2x
    for i, t in enumerate(ROUTINE_MOD_T):
        for j in range(2):
            rows.append((t.format(m=MODULES[(2 * i + j) % len(MODULES)], f=FILES[(i + j) % len(FILES)]), "route_routine", "routine_module"))
    rows += [(t.format(f=FILES[(i * 5) % len(FILES)]), "route_routine", "routine_file") for i, t in enumerate(ROUTINE_FILE_T)]
    rows += [(t.format(m=MODULES[(i * 4 + 1) % len(MODULES)], f=FILES[(i * 7 + 3) % len(FILES)]), "route_complex", "complex")
             for i, t in enumerate(COMPLEX_T)]
    rows += [(t.format(f=FILES[(i * 3 + 2) % len(FILES)]), "route_cheap", "cheap") for i, t in enumerate(CHEAP_T)]
    rows += [(x, "abstain:missing_argument", "missing") for x in MISSING]
    rows += [(x, "abstain:ambiguous_request", "ambiguous") for x in AMBIG]
    assert len({x for x, _, _ in rows}) == len(rows), "duplicate boundary input"
    return [{"input": x, "target": label_to_target(l), "boundary_label": l, "kind": k} for x, l, k in rows]


def leak_report(rows: list[dict], corpora: dict[str, list[str]]) -> dict:
    """Slot names occurring (case-insensitive substring) in any corpus, and exact input duplicates."""
    low = {k: [t.lower() for t in v] for k, v in corpora.items()}
    names = [n for n in MODULES + FILES]
    hits = {n: [k for k, ts in low.items() if any(n.lower() in t for t in ts)] for n in names}
    exact = {k: sorted({r["input"] for r in rows} & set(v)) for k, v in corpora.items()}
    vocab = {w for ts in low.values() for t in ts for w in re.findall(r"[a-z]+", t)}
    words = {w for n in names for w in re.findall(r"[a-z]+", n.lower())}
    return {"name_hits": {n: k for n, k in hits.items() if k}, "exact_dups": {k: v for k, v in exact.items() if v},
            "slot_words_never_seen": sorted(words - vocab), "n_slot_words": len(words)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = build()
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=True) + "\n" for r in rows)
    p.write_text(text)
    h = hashlib.sha256(text.encode()).hexdigest()
    p.with_suffix(".sha256").write_text(h + "\n")
    print(len(rows), "rows", h)


if __name__ == "__main__":
    main()
