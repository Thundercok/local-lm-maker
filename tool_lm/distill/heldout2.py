"""Stage-9 held-out test v2 (200 items): more power for a0 vs hand90, template-disjoint from every earlier set.

Written and frozen (sha256) before stage-9 scoring. Labels follow the data generator's rules (tool_lm/data/generate.py);
written by Claude Code as a stand-in for a human annotator.
  160 boundary items: routine-module 40, routine-file 24, complex 36, cheap 24, missing_argument 18, ambiguous_request 18
   40 regression items: route_local 12, commands 16, unsupported_task 6, needs_cloud_tools 6
Boundary templates are new, each filled with two different names. Their leading verbs occur as a first word in none
of: boundary_set.py, the fresh test, held-out v1 (checked by `check`). Names occur in no earlier corpus.

  python -m tool_lm.distill.heldout2 --out runs/distill_s9_power/test_boundary_heldout2.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from tool_lm.distill.spec import label_to_target

MODULES = ("parcel tracker", "menu planner", "grade calculator", "lyrics fetcher", "carbon estimator", "pollen forecaster",
           "dice roller", "recipe scaler", "bike locator", "meter reader", "clinic scheduler", "rent splitter",
           "tip calculator", "font loader", "bus arrivals feed", "library checkout")
FILES = ("svc/parcels.py", "lib/menu/plan.py", "app/grades.m", "cmd/lyrics/fetch.go", "crates/carbon/est.rs",
         "tests/test_parcels.py", "jobs/pollen_refresh.py", "ui/dice_roll.vue", "src/meter.cc", "tools/rent_split.lua",
         "api/v4/clinic.py", "tests/test_menu_plan.py")

ROUTINE_MOD_T = ("introduce exponential backoff in the {m}", "equip the {m} with a retry policy", "author unit tests for the {m}",
                 "boost the test coverage of the {m}", "link the {m} to {f}", "bridge the {m} and {f}",
                 "pinpoint why the {m} occasionally emits None", "lift the timeout of the {m} and patch the bug",
                 "assert valid arguments at the entry of the {m}", "surface errors from the {m} in the logs instead of hiding them",
                 "rectify the off by one bug in the {m}", "adapt the {m} to an empty input list",
                 "furnish the {m} with a new config flag", "catch the KeyError thrown by the {m}", "test the edge cases of the {m}",
                 "remedy the stale value bug in the {m}", "record failures of the {m} with a warning log",
                 "accommodate missing fields in the {m}", "provide a fallback value in the {m} when the key is absent",
                 "ensure the {m} closes its file handles")
ROUTINE_FILE_T = ("implement a --force switch in {f}", "ignore comment lines in {f}", "produce tests for {f}",
                  "unbreak the failing assertion in {f}", "invoke pytest on {f}", "accept a --max-retries option in {f}",
                  "emit a clear error from {f} when the input is empty", "paginate the results returned by {f}",
                  "tolerate trailing commas in the input of {f}", "default the region parameter in {f} when it is missing",
                  "strengthen the input checks of {f}", "stabilize the failing unit test in {f}")
COMPLEX_T = ("reorganize the {m} across the whole monorepo", "eliminate the deadlock involving {f} and the {m}",
             "envision a new architecture for the {m}", "convert the {m} and all its callers to async",
             "establish the root cause of the production crash in the {m}", "conduct a security audit of the {m} and {f}",
             "reduce memory consumption across every module that imports the {m}", "extract the {m} into an independent service",
             "examine why p95 latency regressed in {f}", "rearchitect the threading of the {m} end to end",
             "eradicate the race condition in {f}", "relocate the {m} data to a new datastore with zero downtime",
             "orchestrate a multi-stage workflow around the {m}", "decompose {f} into an event driven system",
             "consolidate the duplicated logic of the {m} across all packages",
             "benchmark and speed up the hot paths across modules using {f}",
             "assess the scalability of the {m} across the platform", "modernize the {m} and every service depending on it")
CHEAP_T = ("amend the typo in {f}", "realign the indentation of {f}", "purge the unused import from {f}",
           "prepend a one line comment to {f}", "dump the contents of {f}", "neaten the formatting of {f}",
           "erase trailing whitespace in {f}", "document {f} with a brief docstring", "style check {f}", "spell-correct {f}",
           "cleanse the blank lines at the end of {f}", "peek at {f}")
MISSING = ("amend the module", "purge the cache file", "document the endpoint", "relocate the helper", "peek at the config",
           "dump the logfile", "neaten the class", "invoke the script", "stabilize the test", "erase that file",
           "test the method", "realign the template", "unbreak the build script", "equip the handler with retries",
           "author a test for the component", "ignore the fixture", "paginate the view", "catch the exception in the function")
AMBIG = ("unscramble whatever that was", "rectify it", "remedy the problem we hit", "freshen this up", "iron out that stuff",
         "settle the issue from before", "reconcile it like last time", "spruce this up a bit", "unjam the part that broke",
         "fiddle with it until it works", "rejig that", "smarten up this thing", "renovate the mess", "fixup the earlier bit",
         "attend to that", "upgrade this somehow", "massage that into shape", "redress what went wrong")

LOCAL = ("meaning of amortized analysis", "intuitively, what is entropy", "kd tree versus ball tree",
         "pattern for a strong password", "how to greet someone in Tagalog", "aloha", "thanks heaps", "cheers, that worked",
         "why use a ring buffer", "basics of the fourier transform", "explain like I'm new: currying", "Danish word for please")
CMD = {"/diff": "list the hunks I changed", "/undo": "scrap your last modification", "/review": "inspect my pending diff for errors",
       "/commit": "suggest a commit message", "/health": "context window usage", "/trim": "condense the noisy tool output",
       "/handoff": "continue in a new chat with a summary of this one", "/cost": "dollars spent so far",
       "/cancel": "interrupt the current turn", "/retry": "run my last prompt again", "/new": "open a blank conversation",
       "/clear": "erase the terminal output", "/help": "list the available commands", "/quit": "leave rat",
       "/ps": "show active agents", "/quota": "my usage limits"}
UNSUP = ("book a yoga class on monday", "order ramen", "buy a gift for my mom", "remind me about the meeting at 3",
         "send a postcard to Lucia", "play rain sounds")
CLOUD = ("look up the weather forecast online", "roll out the frontend to production", "tail logs from the live api",
         "pull metrics from the prod grafana", "open github and list new pull requests",
         "run load tests against the staging cluster")


def build() -> list[dict]:
    rows: list[tuple[str, str, str, str]] = []
    for i, t in enumerate(ROUTINE_MOD_T):
        for j in range(2):
            rows.append((t.format(m=MODULES[(2 * i + j) % len(MODULES)], f=FILES[(i + 5 * j) % len(FILES)]),
                         "route_routine", "routine_module", "boundary"))
    for i, t in enumerate(ROUTINE_FILE_T):
        for j in range(2):
            rows.append((t.format(f=FILES[(2 * i + j) % len(FILES)]), "route_routine", "routine_file", "boundary"))
    for i, t in enumerate(COMPLEX_T):
        for j in range(2):
            rows.append((t.format(m=MODULES[(2 * i + j + 3) % len(MODULES)], f=FILES[(i + 7 * j) % len(FILES)]),
                         "route_complex", "complex", "boundary"))
    for i, t in enumerate(CHEAP_T):
        for j in range(2):
            rows.append((t.format(f=FILES[(2 * i + j + 1) % len(FILES)]), "route_cheap", "cheap", "boundary"))
    rows += [(x, "abstain:missing_argument", "missing", "boundary") for x in MISSING]
    rows += [(x, "abstain:ambiguous_request", "ambiguous", "boundary") for x in AMBIG]
    rows += [(x, "route_local", "local", "regression") for x in LOCAL]
    rows += [(x, c, "command", "regression") for c, x in CMD.items()]
    rows += [(x, "abstain:unsupported_task", "unsupported", "regression") for x in UNSUP]
    rows += [(x, "abstain:needs_cloud_tools", "cloud", "regression") for x in CLOUD]
    assert len(rows) == 200 and len({r[0] for r in rows}) == 200, (len(rows), len({r[0] for r in rows}))
    return [{"input": x, "target": label_to_target(l), "label": l, "kind": k, "part": p} for x, l, k, p in rows]


def first_word(t: str) -> str:
    return re.findall(r"[a-z]+", t.lower())[0]


def check(rows: list[dict], reserved_first_words: set[str], corpora: dict[str, list[str]]) -> dict:
    low = {k: [t.lower() for t in v] for k, v in corpora.items()}
    return {"boundary_verbs_reused": sorted({first_word(r["input"]) for r in rows if r["part"] == "boundary"} & reserved_first_words),
            "name_hits": {n: h for n in MODULES + FILES if (h := [k for k, ts in low.items() if any(n in t for t in ts)])},
            "exact_dups": {k: v for k, vs in corpora.items() if (v := sorted({r["input"] for r in rows} & set(vs)))}}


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
