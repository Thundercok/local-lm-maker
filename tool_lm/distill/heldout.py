"""Stage-8 held-out test (120 items): template-level holdout from the stage-7 boundary set and the fresh test.

Written and frozen (sha256) BEFORE any stage-8 training. Labels follow the data generator's rules
(tool_lm/data/generate.py); written by Claude Code as a stand-in for a human annotator.
  60 boundary items:  routine-module 14, routine-file 8, complex 14, cheap 10, missing_argument 7, ambiguous_request 7
  60 regression items: route_local 14, one per slash command 30, unsupported_task 8, needs_cloud_tools 8
Boundary items use leading verbs that occur as a first word in neither boundary_set.py nor the fresh test
(checked by `check`), new phrasing templates (each used once), and module/file names found in no earlier corpus.

  python -m tool_lm.distill.heldout --out runs/distill_s8_heldout/test_boundary_heldout.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from tool_lm.distill.spec import label_to_target

MODULES = ("pricing simulator", "label printer", "translation memory", "fraud scorer", "subtitle aligner",
           "reminder scheduler", "ticket deduper", "asset uploader", "survey aggregator", "referral tracker",
           "dns resolver", "thumbnail renderer", "seat allocator", "tax estimator")
FILES = ("svc/pricing_sim.py", "lib/labels/printer.py", "app/fraud_view.swift", "cmd/aligner/start.go",
         "crates/seats/alloc.rs", "tests/test_pricing_sim.py", "jobs/weekly_digest.py", "ui/survey_card.svelte",
         "src/dns_cache.cpp", "tools/referrals.ex")

M, F = MODULES, FILES
ROUTINE_MOD = [
    f"wrap the {M[0]} calls in a retry loop", f"harden the {M[1]} against a null payload",
    f"instrument the {M[2]} with error logs", f"cover the {M[3]} with unit tests", f"attach the {M[4]} to {F[0]}",
    f"repair the null pointer bug in the {M[5]}", f"set a longer timeout on the {M[6]} and resolve the bug",
    f"determine why the {M[7]} yields null on some inputs", f"guard the {M[8]} against duplicate ids",
    f"expose a verbose option in the {M[9]}", f"sanitize inputs coming into the {M[10]}",
    f"enable retry on failure for the {M[11]}", f"integrate the {M[12]} with {F[3]}", f"unit test the {M[13]}",
]
ROUTINE_FILE = [
    f"support a --since argument in {F[1]}", f"skip empty records in {F[2]}", f"cover {F[4]} with tests",
    f"resolve the broken assertion in {F[5]}", f"execute pytest for {F[5]}", f"permit an optional timeout parameter in {F[6]}",
    f"return a proper error from {F[7]} when the field is absent", f"enable pagination in {F[8]}",
]
COMPLEX = [
    f"restructure the {M[1]} throughout the entire codebase", f"chase the intermittent deadlock between {F[0]} and the {M[0]}",
    f"reimagine the architecture behind the {M[2]}", f"port the {M[3]} to async across all services",
    f"uncover the root cause of the outage in the {M[4]}", f"perform a security audit spanning the {M[5]} and {F[9]}",
    f"shrink memory footprint across all modules touching the {M[6]}", f"carve the {M[7]} into a standalone microservice",
    f"explore why tail latency spiked in {F[2]}", f"reengineer the concurrency in the {M[8]} end to end",
    f"solve the race condition between threads in {F[3]}", f"transition the {M[9]} to a new database without downtime",
    f"devise a multi-stage pipeline around the {M[10]}", f"replatform {F[6]} onto an event driven model",
]
CHEAP = [
    f"reindent {F[0]}", f"spellcheck the comments in {F[1]}", f"prune the unused import in {F[2]}",
    f"append a short comment to the top of {F[3]}", f"output the contents of {F[4]}", f"beautify {F[5]}",
    f"dedent the misaligned lines in {F[7]}", f"annotate {F[8]} with a module docstring", f"autoformat {F[9]}",
    f"chop trailing spaces from {F[6]}",
]
MISSING = ["duplicate the class", "comment the function", "cover the handler with tests", "archive the notebook",
           "reindent the template", "minify the script", "beautify the stylesheet"]
AMBIG = ["repair whatever went sideways", "smooth that over", "straighten out the stuff from earlier",
         "revisit it like we discussed", "salvage this somehow", "rescue the bit that died", "mend what you broke"]

LOCAL = ["define a fenwick tree", "describe reservoir sampling in plain words", "contrast the actor model with csp",
         "craft a pattern matching an ipv6 address", "translate goodbye into Finnish", "g'day", "salutations",
         "appreciate the help", "outline how a cuckoo filter works", "compare simulated annealing and tabu search",
         "clarify what a monad is", "Romanian for good night?", "sketch the idea behind a suffix array",
         "expression that accepts a us zip code"]
CMD = {"/status": "overview of the session right now", "/diff": "which lines changed locally",
       "/undo": "roll back your latest edit", "/review": "scan my uncommitted changes for bugs",
       "/commit": "draft a commit message for what is staged", "/prdraft": "prepare a pull request description",
       "/health": "is the conversation context nearly full", "/trim": "shorten the bulky tool outputs above",
       "/rewind": "drop the most recent turn from the chat", "/handoff": "carry this over to a new chat with a recap",
       "/doctor": "the session seems frozen, repair it", "/verify": "cross-check your last reply",
       "/quota": "remaining usage allowance and reset time", "/ps": "background tasks currently active",
       "/log": "earlier messages of this chat please", "/history": "my recent runs in every project",
       "/cost": "today's expenses in tokens and dollars", "/cancel": "halt the running turn immediately",
       "/retry": "send my last request again", "/new": "fresh empty chat please", "/clear": "blank the terminal",
       "/help": "which commands exist", "/quit": "exit the program", "/open": "bring up the edited file in my editor",
       "/f": "locate a file by its name", "/pin": "attach these notes to my next message",
       "/diet": "tokens saved by compression so far", "/allow": "permit the tool call you blocked",
       "/why": "why were claims marked unverified", "/check": "result of the post-build check"}
UNSUP = ["rent a car in Porto", "order sushi to my door", "book a massage on sunday", "wire 20 euros to Mateo",
         "set an alarm for 6am", "buy concert tickets", "message my sister happy new year", "stream some jazz"]
CLOUD = ["google the latest python release", "ship the backend to production", "stream live logs from the prod servers",
         "query the production users table", "check the cloud provider status page now",
         "run end to end tests in a real browser against staging", "upload the docker image to the registry",
         "renew the production tls certificate"]

KIND = {"routine_module": ("route_routine", ROUTINE_MOD), "routine_file": ("route_routine", ROUTINE_FILE),
        "complex": ("route_complex", COMPLEX), "cheap": ("route_cheap", CHEAP),
        "missing": ("abstain:missing_argument", MISSING), "ambiguous": ("abstain:ambiguous_request", AMBIG)}


def build() -> list[dict]:
    rows = [(x, l, k, "boundary") for k, (l, xs) in KIND.items() for x in xs]
    rows += [(x, "route_local", "local", "regression") for x in LOCAL]
    rows += [(x, c, "command", "regression") for c, x in CMD.items()]
    rows += [(x, "abstain:unsupported_task", "unsupported", "regression") for x in UNSUP]
    rows += [(x, "abstain:needs_cloud_tools", "cloud", "regression") for x in CLOUD]
    assert len(rows) == 120 and len({r[0] for r in rows}) == 120
    return [{"input": x, "target": label_to_target(l), "label": l, "kind": k, "part": p} for x, l, k, p in rows]


def first_word(t: str) -> str:
    return re.findall(r"[a-z]+", t.lower())[0]


def check(rows: list[dict], reserved_first_words: set[str], corpora: dict[str, list[str]]) -> dict:
    bad_verbs = sorted({first_word(r["input"]) for r in rows if r["part"] == "boundary"} & reserved_first_words)
    low = {k: [t.lower() for t in v] for k, v in corpora.items()}
    hits = {n: [k for k, ts in low.items() if any(n in t for t in ts)] for n in MODULES + FILES}
    exact = {k: sorted({r["input"] for r in rows} & set(v)) for k, v in corpora.items()}
    return {"boundary_verbs_reused": bad_verbs, "name_hits": {n: k for n, k in hits.items() if k},
            "exact_dups": {k: v for k, v in exact.items() if v}}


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
