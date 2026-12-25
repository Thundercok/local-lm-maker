"""Stage-11 held-out test v3 (80 items) and the stage-11 top-up set (20 routine-on-named-file items).

Written and frozen (sha256) BEFORE the top-up is amplified and before any v3 scoring. Labels follow the data generator's
rules (tool_lm/data/generate.py); written by Claude Code as a stand-in for a human annotator.

Held-out v3: 64 boundary (routine-module 16, routine-file 16, complex 10, cheap 8, missing 7, ambiguous 7)
             + 16 regression (local 4, commands 8, unsupported 2, cloud 2). One fill per template (80 templates).
Top-up:      20 routine-on-named-file items; the kind stage 10 got only 15/24 on.
Disjointness (asserted by `check`):
  - v3 boundary leading verbs and top-up leading verbs are never a first word of the boundary set, the fresh test,
    held-out v1/v2, or any stage-10/11 teacher rewrite; v3 and top-up verbs are disjoint from each other.
  - v3 and top-up names occur in no earlier corpus (train, val, test_id, test_ood, paraphrases, pools, fresh, boundary
    set, held-out v1/v2, unlabeled pool, all rewrites), and v3 names do not occur in the top-up and vice versa.

  python -m tool_lm.distill.heldout3 --out-dir runs/distill_s11_replicate
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from tool_lm.distill.boundary_set import build as build_boundary
from tool_lm.distill.linear import load_rows
from tool_lm.distill.spec import label_to_target

MODULES = ("seat reserver", "invoice numberer", "pet registry", "ferry timetable", "glossary builder",
           "snow alert notifier", "trivia scorer", "commute planner")
FILES = ("svc/ferries.py", "lib/trivia/score.py", "app/pets.swift", "cmd/glossary/main.go", "crates/snow/alert.rs",
         "tests/test_ferries.py", "jobs/commute_digest.py", "ui/seat_map.vue")

ROUTINE_MOD = ("retrofit the {m} with a retry on timeout", "outfit the {m} with unit tests",
               "fortify the {m} against null inputs", "debounce repeated calls in the {m}",
               "memoize the lookup inside the {m}", "throttle the outgoing requests of the {m}",
               "reinforce the error handling of the {m}", "safeguard the {m} from an empty response",
               "instill logging of failed calls in the {m}", "tether the {m} to {f}",
               "shore up the {m} so it handles a missing key", "cushion the {m} against slow responses with a longer timeout",
               "backfill tests for the {m}", "sanity check the arguments passed to the {m}",
               "trap the exception raised inside the {m}", "squash the off by one bug in the {m}")
ROUTINE_FILE = ("retool {f} to take a --verbose flag", "bolster the argument parsing in {f}", "rig {f} to skip header rows",
                "nudge {f} to accept a --since date", "untwist the failing assertion in {f}", "exercise {f} with pytest",
                "grant {f} a --dry-run option", "chunk the results of {f} into pages", "coax {f} into ignoring blank lines",
                "backstop {f} with a clear error when the input file is missing", "quiet the flaky test in {f}",
                "allow {f} to read from stdin", "enforce input validation in {f}", "spot fix the crash on empty rows in {f}",
                "lengthen the request timeout in {f}", "parametrize the test in {f}")
COMPLEX = ("rewire the {m} and every caller across the monorepo", "unravel the deadlock between the {m} and {f}",
           "reconceive the architecture of the {m}", "shift the {m} and all its consumers to async io",
           "root cause the intermittent outage in the {m}", "pentest the {m} across the whole platform",
           "slash memory usage across every service that loads the {m}", "peel the {m} off into its own microservice",
           "dissect the p99 latency regression across modules calling {f}",
           "transform the {m} into an event sourced system end to end")
CHEAP = ("retype the misspelled word in {f}", "indent {f} consistently", "cull the unused import in {f}",
         "jot a one line comment at the top of {f}", "view {f}", "normalize the quote style in {f}",
         "chomp trailing whitespace in {f}", "glance at {f}")
MISSING = ("cull the old file", "glance at the config file", "retool the script", "quiet the warning in the module",
           "jot a docstring for the class", "view the notebook", "squash the bug in the handler")
AMBIG = ("wrangle that thing", "unmuddle this", "nurse it back to working", "square away the stuff from before",
         "whip this into shape", "tinker with it", "doctor that bit")
LOCAL = ("gist of dynamic programming", "mutex vs semaphore in plain words", "good night", "what does idempotent mean")
CMD = {"/undo": "take back the edit you just made", "/cost": "how much money have I burned", "/help": "what commands are there",
       "/quit": "shut rat down please", "/diff": "what did I change so far", "/retry": "try my previous prompt once more",
       "/ps": "which agents are running", "/new": "kick off a brand new chat"}
UNSUP = ("reserve a table for two tonight", "water my plants")
CLOUD = ("check the live status page of our cdn", "push the backend to prod")

TOPUP_FILES = ("svc/kiosk.py", "lib/tides/table.py", "app/odometer.kt", "cmd/badge/print.go", "crates/hops/brew.rs",
               "tests/test_kiosk.py", "jobs/tide_sync.py", "ui/badge_form.vue", "src/thermo.c", "tools/hops.rb")
TOPUP = ("endow {f} with a --quiet flag", "sidestep blank rows in {f}", "pen a test for the parse function in {f}",
         "resuscitate the failing assertion in {f}", "fire pytest at {f}", "supply paging in {f}",
         "arm {f} with input validation", "redirect errors in {f} to stderr with a clear message",
         "forgive trailing spaces in the input of {f}", "prefill the region argument in {f} when it is empty",
         "steady the flaky unit test in {f}", "widen the timeout in {f}", "grow {f} a --since option",
         "ditch header rows when {f} reads the csv", "lace {f} with logging for failed requests",
         "vet the arguments passed to {f}", "mock the network call in the test for {f}", "batch the inserts done by {f}",
         "cap the retries in {f} at three", "honor the --limit flag in {f}")


def first_word(t: str) -> str:
    return (re.findall(r"[a-z]+", t.lower()) or [""])[0]


def build() -> list[dict]:
    rows: list[tuple[str, str, str, str]] = []
    rows += [(t.format(m=MODULES[i % 8], f=FILES[(i + 3) % 8]), "route_routine", "routine_module", "boundary") for i, t in enumerate(ROUTINE_MOD)]
    rows += [(t.format(f=FILES[i % 8]), "route_routine", "routine_file", "boundary") for i, t in enumerate(ROUTINE_FILE)]
    rows += [(t.format(m=MODULES[(i + 2) % 8], f=FILES[(i + 5) % 8]), "route_complex", "complex", "boundary") for i, t in enumerate(COMPLEX)]
    rows += [(t.format(f=FILES[(i + 1) % 8]), "route_cheap", "cheap", "boundary") for i, t in enumerate(CHEAP)]
    rows += [(x, "abstain:missing_argument", "missing", "boundary") for x in MISSING]
    rows += [(x, "abstain:ambiguous_request", "ambiguous", "boundary") for x in AMBIG]
    rows += [(x, "route_local", "local", "regression") for x in LOCAL]
    rows += [(x, c, "command", "regression") for c, x in CMD.items()]
    rows += [(x, "abstain:unsupported_task", "unsupported", "regression") for x in UNSUP]
    rows += [(x, "abstain:needs_cloud_tools", "cloud", "regression") for x in CLOUD]
    assert len(rows) == 80 and len({r[0] for r in rows}) == 80
    return [{"input": x, "target": label_to_target(l), "label": l, "kind": k, "part": p} for x, l, k, p in rows]


def build_topup() -> list[dict]:
    rows = [t.format(f=TOPUP_FILES[i % len(TOPUP_FILES)]) for i, t in enumerate(TOPUP)]
    assert len(rows) == 20 and len(set(rows)) == 20
    return [{"input": x, "target": label_to_target("route_routine"), "boundary_label": "route_routine", "kind": "routine_file"} for x in rows]


def earlier_corpora() -> dict[str, list[str]]:
    from tool_lm.distill.stage3 import D, S1

    paths = {"train": D / "train.jsonl", "val": D / "val.jsonl", "test_id": D / "test_id.jsonl", "test_ood": D / "test_ood.jsonl",
             "paraphrases": S1 / "teacher/paraphrases.jsonl", "pools_v2": Path("runs/distill_s5_spec/pools_v2.jsonl"),
             "fresh": Path("runs/distill_s5_spec/test_ood_fresh.frozen.jsonl"),
             "heldout1": Path("runs/distill_s8_heldout/test_boundary_heldout.frozen.jsonl"),
             "unlabeled_pool": Path("runs/distill_s8_heldout/unlabeled_pool.jsonl"),
             "heldout2": Path("runs/distill_s9_power/test_boundary_heldout2.frozen.jsonl"),
             "rewrites_s10": Path("runs/distill_s10_amplify/hand_para.jsonl")}
    out = {k: [r["input"] for r in load_rows(p)] for k, p in paths.items()}
    for p in sorted(glob.glob("runs/distill_s11_replicate/para_*/hand_para.jsonl")):
        out[p] = [r["input"] for r in load_rows(Path(p))]
    out["boundary_set"] = [r["input"] for r in build_boundary()]
    return out


def check(v3: list[dict], topup: list[dict]) -> dict:
    corp = earlier_corpora()
    reserved = {first_word(t) for k, ts in corp.items() if k not in ("train", "val", "test_id", "test_ood", "paraphrases", "pools_v2", "unlabeled_pool") for t in ts}
    v3_verbs = {first_word(r["input"]) for r in v3 if r["part"] == "boundary"}
    top_verbs = {first_word(r["input"]) for r in topup}
    low = {k: [t.lower() for t in ts] for k, ts in corp.items()}
    names_v3, names_top = MODULES + FILES, TOPUP_FILES
    rep = {"v3_verbs_reused": sorted(v3_verbs & reserved), "topup_verbs_reused": sorted(top_verbs & reserved),
           "v3_topup_verb_overlap": sorted(v3_verbs & top_verbs),
           "name_hits": {n: h for n in names_v3 + names_top if (h := [k for k, ts in low.items() if any(n in t for t in ts)])},
           "v3_names_in_topup": [n for n in names_v3 if any(n in r["input"] for r in topup)],
           "topup_names_in_v3": [n for n in names_top if any(n in r["input"] for r in v3)],
           "exact_dups": {k: v for k, ts in corp.items() if (v := sorted({r["input"].lower() for r in v3 + topup} & {t.lower() for t in ts}))},
           "n_v3_boundary_verbs": len(v3_verbs), "n_topup_verbs": len(top_verbs)}
    bad = {k: v for k, v in rep.items() if not k.startswith("n_") and v}
    assert not bad, bad
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    v3, top = build(), build_topup()
    rep = check(v3, top)
    d = Path(args.out_dir)
    frozen = d / "test_boundary_heldout3.frozen.jsonl"
    assert not frozen.exists(), "held-out v3 already frozen; do not rebuild over it"
    text = "".join(json.dumps(r, ensure_ascii=True) + "\n" for r in v3)
    frozen.write_text(text)
    h = hashlib.sha256(text.encode()).hexdigest()
    (d / "test_boundary_heldout3.sha256").write_text(h + "\n")
    (d / "heldout3_frozen_at.txt").write_text(datetime.now(timezone.utc).isoformat() + "\n")
    (d / "topup.jsonl").write_text("".join(json.dumps(r, ensure_ascii=True) + "\n" for r in top))
    (d / "heldout3_check.json").write_text(json.dumps(rep, indent=1))
    print(len(v3), "v3 rows", h, "| topup", len(top), "|", rep["n_v3_boundary_verbs"], rep["n_topup_verbs"])


if __name__ == "__main__":
    main()
