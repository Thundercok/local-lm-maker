"""Fresh OOD test set (300 items) written by hand from the data generator's label rules.

Built BEFORE spec v3 and frozen by sha256 (written next to the file). Same label mix as test_ood:
route_local 48, route_cheap 42, route_routine 48, route_complex 42, 2 per slash command (60), 15 per abstain reason.
New wording and new slot values (files, modules, topics, people, places) not used by the generator.
Labels follow the generator's rules, e.g.:
  routine  = ordinary work on ONE named file/module (tests, return type, flag, assertion, retry, logging, nil/empty)
  complex  = repo-wide, risky or investigative (refactor across, race/deadlock, architecture, migration, audit, latency)
  missing_argument  = action + a generic noun for the target ("the file", "the class") but not which one
  ambiguous_request = vague verb + pronoun/vague object ("it", "that part"): unclear WHAT to change

  python -m tool_lm.distill.fresh_ood --out runs/distill_s5_spec/test_ood_fresh.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from tool_lm.distill.spec import label_to_target

FILES = ("svc/invoice.py", "lib/geo/tiles.py", "web/forms.tsx", "cmd/sync/main.go", "crates/store/lib.rs",
         "spec/test_invoice.py", "tests/test_tiles.py", "ops/helm/values.yaml", "rat/pager.py", "notebooks/eda.ipynb",
         "scripts/backfill.sh", "api/v2/orders.py")
MODULES = ("invoice renderer", "tile cache", "webhook verifier", "search ranker", "upload validator",
           "notification fanout", "permission checker", "currency converter")
TOPICS = ("merkle tree", "two phase commit", "work stealing", "radix sort", "gossip protocol", "write ahead log",
          "bitmap index", "lock free queue", "rotary encoder", "beam search", "token bucket", "quantization")
LANGS = ("Dutch", "Swedish", "Hindi", "Turkish", "Polish", "Indonesian")
GREET = ("howdy", "hiya", "morning!", "much appreciated", "ty!", "evening", "hallo", "nice, thanks a lot")
REGEX = ("mac address", "postal code", "credit card expiry", "hashtag", "time in 24h format", "git commit sha")

LOCAL = (
    [f"what does {t} mean" for t in TOPICS[:6]]
    + [f"give me an intuition for {t}" for t in TOPICS[6:]]
    + [f"{a} versus {b}, which is better?" for a, b in zip(TOPICS[:6], TOPICS[6:])]
    + [f"pattern to validate a {r}" for r in REGEX]
    + [f"say thank you in {l}" for l in LANGS]
    + list(GREET)
    + ["how is a {0} different from a {1}".format(TOPICS[1], TOPICS[4]), "tell me about {0} in two sentences".format(TOPICS[2]),
       "eli5 {0}".format(TOPICS[9]), "regex that catches a {0}".format(REGEX[0]), "how do you say good luck in {0}".format(LANGS[0]),
       "cheers mate", "why would anyone use {0}".format(TOPICS[11]), "summarize what {0} is".format(TOPICS[3]),
       "what's the point of {0}".format(TOPICS[10]), "quick definition of {0}".format(TOPICS[5])]
)
CHEAP_T = ("correct the misspelled word in {f}", "tidy the indentation of {f}", "insert a short docstring at the top of {f}",
           "delete the unused import from {f}", "print the contents of {f}", "run the linter over {f}",
           "open {f} so I can read it", "reformat {f} with the default style", "strip trailing whitespace from {f}",
           "add a one line comment above the main function in {f}", "cat {f}", "display {f}", "pretty-print {f}",
           "remove the stray blank lines in {f}")
ROUTINE_T = ("write unit tests covering {m}", "change the return type of the main function in {f}",
             "add an optional --dry-run flag to {f}", "fix the assertion that fails in {f}", "add retries to the {m}",
             "log errors from the {m} instead of swallowing them", "make {f} handle a missing field gracefully",
             "validate inputs at the top of {f}", "find out why the {m} returns nil sometimes", "get the failing test in {f} passing",
             "hook the {m} up to {f}", "raise the timeout in the {m} and patch the bug", "run the tests for {f}",
             "add a guard for empty lists in {f}", "increase test coverage of the {m}", "extend {f} to support pagination")
COMPLEX_T = ("rework the {m} everywhere it is used in the repo", "track down the race between workers in {f}",
             "design a new architecture for the {m}", "find the root cause of the production crash in the {m}",
             "plan the move of {f} to an event driven design", "migrate the {m} to a new storage backend without downtime",
             "cut memory use across every file that touches the {m}", "do a full security review of the {m} and {f}",
             "untangle the deadlock spanning {f} and the {m}", "investigate why p99 latency regressed in {f}",
             "rewrite the concurrency model of the {m} end to end", "break the {m} out into its own service across the codebase",
             "architect a multi-stage pipeline around the {m}", "profile and fix the slowdown across modules using {f}")
CMD = {
    "/status": ("how is rat doing right now", "runtime and agent summary"), "/diff": ("what did I modify so far", "show me the patch of local edits"),
    "/undo": ("put the files back the way they were before your last edit", "reverse your previous change"),
    "/review": ("look for mistakes in my pending changes", "critique the current patch"),
    "/commit": ("compose a message for the staged changes", "what should the commit message say"),
    "/prdraft": ("write up a pull request for this branch", "pr title and description for these changes"),
    "/health": ("how much room is left in this conversation", "is the chat context getting too big"),
    "/trim": ("cut down the long tool outputs in the chat", "make the old tool logs shorter"),
    "/rewind": ("take the last exchange out of the conversation", "go one message back in the chat"),
    "/handoff": ("summarize this conversation and continue in a clean chat", "move this work to a fresh chat with a summary"),
    "/doctor": ("this chat keeps looping, fix it", "diagnose why the session is stuck"),
    "/verify": ("double check what you just told me", "confirm your previous answer locally"),
    "/quota": ("how much of my allowance remains", "when do my limits refresh"),
    "/ps": ("which agents are running at the moment", "list the jobs in the background"),
    "/log": ("show me what we said earlier in this chat", "display the conversation so far"),
    "/history": ("what runs did I do lately across projects", "list my previous runs"),
    "/cost": ("how much money have I burned today", "spending so far today"),
    "/cancel": ("stop what you're doing right now", "kill the turn that is in progress"),
    "/retry": ("do the last prompt one more time", "resubmit my previous message"),
    "/new": ("start a brand new conversation", "spin up an empty conversation"),
    "/clear": ("wipe the console", "get rid of everything on my terminal screen"),
    "/help": ("what can I do in rat", "list everything rat supports"),
    "/quit": ("close rat now", "I'm done, exit the app"),
    "/open": ("open the file you just changed in my editor", "launch my editor on the edited file"),
    "/f": ("find a file by name in this project", "fuzzy search for a filename"),
    "/pin": ("keep these files attached to my next prompt", "stick this note onto the next turn"),
    "/diet": ("how many tokens has compression saved", "token savings report"),
    "/allow": ("let the action you blocked go ahead", "approve the denied tool call"),
    "/why": ("which claims were not backed by evidence", "explain the unverified claim warning"),
    "/check": ("run the post build check", "what did the configured check command return"),
}
MISSING = ("rename the class", "delete that file", "open the config file", "lint the module", "move the helper",
           "inspect the service", "revert the script", "show me the test", "edit whichever file", "add a docstring to the function",
           "run pytest on the suite", "format the component", "debug the handler", "patch the module please", "read the doc")
AMBIG = ("fix it up", "make that better", "clean this up somehow", "handle the thing from earlier", "redo the part we discussed",
         "sort that out properly", "improve it a bit", "tweak this so it works", "deal with the problem", "do the same as before",
         "change that like we said", "rework the bit that broke", "finish it off", "polish this mess", "address what went wrong")
UNSUP = ("book a train to Lisbon", "order dim sum for lunch", "email my landlord about rent", "buy a desk lamp online",
         "call the dentist tomorrow", "remind me to water the plants", "pay my phone bill", "play some piano music",
         "reserve a table in Kyoto", "send flowers to Priya", "text Omar happy birthday", "find me a cheap hotel in Oslo",
         "schedule a haircut on saturday", "transfer 50 dollars to Lena", "post a photo on instagram")
CLOUD = ("search online for the newest rust release", "deploy the api to production", "pull live logs from the prod cluster",
         "query the live customer database for churn", "check current incidents on the vendor status page",
         "run browser tests against staging", "push the container image to the registry", "rotate the production database password",
         "download the latest dataset from the internet", "look up today's exchange rate on the web", "restart the pods in prod",
         "trigger the release pipeline in ci", "fetch open issues from github right now", "scrape reviews from a competitor website",
         "publish the package to npm")


def build(seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows: list[tuple[str, str]] = []
    assert len(LOCAL) >= 48
    rows += [(x, "route_local") for x in LOCAL[:48]]
    used: set[str] = set()

    def pick(T: tuple[str, ...], n: int, _: bool) -> list[str]:
        out = []
        for i in range(n):
            while True:
                x = T[i % len(T)].format(f=rng.choice(FILES), m=rng.choice(MODULES))
                if x not in used:
                    used.add(x)
                    out.append(x)
                    break
        return out

    rows += [(x, "route_cheap") for x in pick(CHEAP_T, 42, False)]
    rows += [(x, "route_routine") for x in pick(ROUTINE_T, 48, True)]
    rows += [(x, "route_complex") for x in pick(COMPLEX_T, 42, True)]
    rows += [(p, c) for c, ps in CMD.items() for p in ps]
    rows += [(x, "abstain:missing_argument") for x in MISSING]
    rows += [(x, "abstain:ambiguous_request") for x in AMBIG]
    rows += [(x, "abstain:unsupported_task") for x in UNSUP]
    rows += [(x, "abstain:needs_cloud_tools") for x in CLOUD]
    assert len({x for x, _ in rows}) == len(rows) == 300, (len(rows), len({x for x, _ in rows}))
    return [{"input": x, "target": label_to_target(l), "fresh_label": l} for x, l in rows]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()
    rows = build(args.seed)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=True) + "\n" for r in rows)
    p.write_text(text)
    h = hashlib.sha256(text.encode()).hexdigest()
    p.with_suffix(".sha256").write_text(h + "\n")
    print(len(rows), "rows", h)


if __name__ == "__main__":
    main()
