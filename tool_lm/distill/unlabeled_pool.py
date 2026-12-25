"""Stage-8 unlabeled candidate pool: generator-style requests whose label is hidden until "a human" labels them.

Stands in for a company's unlabeled traffic. Each item carries its rule label (generator rules), but the
selection step only sees the input; the label is revealed only for the k selected items (simulated annotator).
Label mix roughly follows test_ood. Names and templates are new; `check` asserts no held-out module/file name,
no held-out boundary leading verb and no exact duplicate of any held-out input occurs here.

  python -m tool_lm.distill.unlabeled_pool --out runs/distill_s8_heldout/unlabeled_pool.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from tool_lm.distill import heldout as H
from tool_lm.distill.spec import label_to_target

MODULES = ("order router", "email templater", "cart merger", "badge issuer", "log shipper", "quiz grader",
           "image cropper", "route planner", "stock ticker", "password hasher", "oauth bridge", "shift roster")
FILES = ("svc/cart.py", "lib/quiz/grade.py", "app/badge.dart", "cmd/shipper/main.go", "crates/crop/lib.rs",
         "tests/test_cart.py", "jobs/reindex.py", "ui/stock_ticker.jsx", "src/hasher.c", "tools/route_plan.pl",
         "tests/test_roster.py", "api/v1/orders_admin.py")
TOPICS = ("fenwick heap", "bloom counter", "saga pattern", "crdt", "lamport timestamp", "rendezvous hashing",
          "huffman coding", "dijkstra's algorithm", "a star search", "mvcc", "paxos", "sharding")
LANGS = ("Greek", "Czech", "Hebrew", "Malay", "Swahili", "Ukrainian")

ROUTINE = ("add retry logic to the {m}", "write tests for the {m}", "fix the bug where the {m} returns an empty dict",
           "add logging to the {m}", "connect the {m} with {f}", "make the {m} handle a timeout", "add a --json flag to {f}",
           "fix the failing test in {f}", "handle None input in {f}", "add type hints and tests to {f}",
           "check why the {m} drops the last item", "add validation to the {m}")
COMPLEX = ("refactor the {m} across all services", "track down the memory leak across modules using the {m}",
           "redesign the {m} architecture", "debug the race in {f} under load", "migrate the {m} to a message queue",
           "do a security review of the {m}", "investigate the latency spike in the {m}",
           "rewrite the {m} as an async service end to end")
CHEAP = ("fix the typo in {f}", "remove the unused import in {f}", "format {f}", "show {f}", "add a docstring to {f}",
         "strip trailing spaces in {f}", "lint {f}", "add a comment at the top of {f}")
LOCAL = ("what is {t}", "explain {t} simply", "{t} vs {u}?", "how does {t} work", "say hello in {l}",
         "how do I say thanks in {l}")
GREET = ("hey hey", "hello again", "many thanks", "good evening", "yo!", "thanks so much")
CMD = {"/status": ("session status", "show me the agents and runtime"), "/diff": ("show my changes", "git diff please"),
       "/undo": ("undo that edit", "revert your last change"), "/review": ("review my diff", "any bugs in my changes?"),
       "/commit": ("commit message for staged files", "write the commit message"),
       "/prdraft": ("draft the pr", "pull request text please"), "/health": ("context health", "how full is the context"),
       "/trim": ("trim tool output", "compact the old logs in chat"), "/rewind": ("undo the last turn in chat", "rewind one turn"),
       "/handoff": ("hand off to a fresh chat", "summarize and start over in a new chat"),
       "/doctor": ("chat is stuck", "fix this looping session"), "/verify": ("verify that answer", "double-check that"),
       "/quota": ("quota left?", "when does my quota reset"), "/ps": ("running jobs", "what agents are running"),
       "/log": ("show the chat log", "transcript of this chat"), "/history": ("run history", "past runs across projects"),
       "/cost": ("cost today", "how much did I spend"), "/cancel": ("cancel this", "stop the turn"),
       "/retry": ("retry that", "try the last prompt again"), "/new": ("new chat", "start over with an empty chat"),
       "/clear": ("clear screen", "clear the terminal"), "/help": ("help", "show the commands"),
       "/quit": ("quit", "exit rat"), "/open": ("open the changed file", "show the edited file in the editor"),
       "/f": ("find file", "fuzzy find a file"), "/pin": ("pin this file", "pin a note to the next prompt"),
       "/diet": ("token savings", "diet stats"), "/allow": ("allow it", "approve the blocked tool"),
       "/why": ("why unverified?", "why was that claim flagged"), "/check": ("run the check", "post build check result")}
MISSING = ("{v} the file", "{v} the module", "{v} that file", "{v} the test", "{v} the config", "{v} the function")
MISSING_V = ("open", "edit", "lint", "format", "rename", "delete", "debug", "update")
AMBIG = ("{v} it", "{v} that", "{v} this mess", "{v} the thing from before", "{v} the broken part")
AMBIG_V = ("fix", "improve", "clean up", "redo", "sort out", "tweak", "handle", "change")
UNSUP = ("book a flight to {p}", "order pizza tonight", "email {n} about the invoice", "buy a new phone",
         "call {n} tomorrow", "remind me to stretch at 5", "play podcasts", "reserve a hotel in {p}")
CLOUD = ("search the web for {q}", "deploy {r} to prod", "check live alerts in production", "query the prod database for {q}",
         "download {q} from the internet", "push the {r} image to the registry", "run browser tests against staging",
         "fetch live ci logs for {r}")
SLOT = {"p": ("Lima", "Hanoi", "Cairo"), "n": ("Ana", "my boss", "the landlord"), "q": ("new CVEs", "user churn", "release notes"),
        "r": ("main", "the api", "hotfix-3")}

N = {"route_routine": 100, "route_complex": 80, "route_cheap": 80, "route_local": 80, "abstain:missing_argument": 40,
     "abstain:ambiguous_request": 40, "abstain:unsupported_task": 20, "abstain:needs_cloud_tools": 20}


def build(seed: int = 88) -> list[dict]:
    rng = random.Random(seed)
    seen: set[str] = set()
    rows: list[tuple[str, str]] = []

    def fill(T: tuple[str, ...], label: str, n: int, gen) -> None:
        tries = 0
        while sum(1 for _, l in rows if l == label) < n and tries < 10000:
            tries += 1
            x = gen(rng.choice(T))
            if x not in seen:
                seen.add(x)
                rows.append((x, label))

    mf = lambda t: t.format(m=rng.choice(MODULES), f=rng.choice(FILES))
    fill(ROUTINE, "route_routine", N["route_routine"], mf)
    fill(COMPLEX, "route_complex", N["route_complex"], mf)
    fill(CHEAP, "route_cheap", N["route_cheap"], mf)
    fill(LOCAL + GREET, "route_local", N["route_local"],
         lambda t: t.format(**dict(zip("tu", rng.sample(TOPICS, 2))), l=rng.choice(LANGS)))
    fill(MISSING, "abstain:missing_argument", N["abstain:missing_argument"], lambda t: t.format(v=rng.choice(MISSING_V)))
    fill(AMBIG, "abstain:ambiguous_request", N["abstain:ambiguous_request"], lambda t: t.format(v=rng.choice(AMBIG_V)))
    sl = lambda t: t.format(**{k: rng.choice(v) for k, v in SLOT.items() if "{" + k + "}" in t})
    fill(UNSUP, "abstain:unsupported_task", N["abstain:unsupported_task"], sl)
    fill(CLOUD, "abstain:needs_cloud_tools", N["abstain:needs_cloud_tools"], sl)
    rows += [(p, c) for c, ps in CMD.items() for p in ps if p not in seen]
    return [{"input": x, "target": label_to_target(l), "label": l} for x, l in rows]


def check(rows: list[dict], held: list[dict]) -> dict:
    hv = {H.first_word(r["input"]) for r in held if r["part"] == "boundary"}
    text = [r["input"].lower() for r in rows]
    return {"heldout_names_used": [n for n in H.MODULES + H.FILES if any(n in t for t in text)],
            "heldout_boundary_verbs_used": sorted({H.first_word(r["input"]) for r in rows} & hv),
            "exact_dups_with_heldout": sorted({r["input"] for r in rows} & {r["input"] for r in held})}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = build()
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows))


if __name__ == "__main__":
    main()
