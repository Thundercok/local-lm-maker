"""Held-out OOD split for the learn-from-corrections loop (finding TL-01).

The loop's work stream draws its "new-domain" requests from the generator's OOD samplers, i.e.
the same templates and entity pools that produced ``test_ood``. For any mode that trains on the
stream, ``test_ood`` therefore measures adaptation to a domain it was shown, not OOD
generalisation; the loop reports it as ``test_new_domain``.

This module builds a third family of templates and word pools (prefix ``HO_``), disjoint from
both the ID and the OOD families in ``generate.py``, and writes ``test_heldout.jsonl``. The
stream never calls these samplers. ``disjointness_report`` is the automated check:

- no ``HO_`` pool value equals any ID/OOD pool value in ``generate.py``;
- no held-out prompt equals (normalised) a prompt of any committed split;
- no held-out prompt has a word-Jaccard >= 0.5 neighbour in ``train`` or in the loop stream
  (default config, several stream seeds);
- the share of held-out word tokens never seen in train or the stream.

    python -m tool_lm.data.heldout                # rewrite splits_v3/test_heldout.jsonl (+ manifest)
    python -m tool_lm.data.heldout --check-only   # print the disjointness report, write nothing
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Callable

from tool_lm.data import generate as gen
from tool_lm.data.schema import ABSTAIN_REASONS, SLASH_COMMANDS, canonicalize_decision

HELDOUT_SPLIT = "test_heldout"
HELDOUT_SEED = 20261227
NEIGHBOUR_J = 0.5

# --- Held-out pools (disjoint from every ID_/OOD_ pool in generate.py) ---

HO_TOPICS = (
    "merkle trees", "gossip protocols", "quorum reads", "lamport timestamps", "huffman coding",
    "red-black trees", "paxos", "sharding", "sparse matrices", "endianness",
    "garbage collection", "write-ahead journaling",
)
HO_GREETINGS = ("howdy", "hiya", "g'day", "ahoy", "namaste", "salutations", "aloha")
HO_REGEX_TARGETS = ("mac addresses", "postal codes", "isbn numbers", "base64 strings", "hh:mm times")
HO_LANGS = ("Dutch", "Swedish", "Hindi", "Turkish", "Polish")
HO_FILES = (
    "web/routes/index.jsx", "cmd/agent/main.go", "src/billing/invoice.rb", "crates/net/socket.rs",
    "scripts/deploy.sh", "spec/user_spec.rb", "include/vec.hpp", "src/lib.c", "android/app/build.gradle",
    "Makefile", "Dockerfile", "migrations/0042_add_index.sql",
)
HO_MODULES = (
    "invoice renderer", "geo resolver", "thumbnail generator", "csv importer", "search ranker",
    "image resizer", "permissions checker", "digest mailer", "upload throttler", "sitemap emitter",
)

HO_COMMAND_PHRASES: dict[str, tuple[str, ...]] = {
    "/status": ("how is everything looking", "snapshot of what rat is up to"),
    "/diff": ("what got altered so far", "reveal the modifications i have not committed yet"),
    "/undo": ("put my sources back the way they were before your edit", "unapply your most recent file write"),
    "/review": ("scrutinise the patch i am about to commit", "proofread my code delta for defects"),
    "/commit": ("word a summary line for what i staged", "come up with a commit headline"),
    "/prdraft": ("pen the merge proposal text", "write up this branch for reviewers"),
    "/health": ("are we running out of room in the conversation", "gauge how bloated this dialogue is"),
    "/trim": ("purge stale tool chatter", "toss the long command dumps from earlier"),
    "/rewind": ("scrap the latest exchange and go back", "retract my most recent message in the dialogue"),
    "/handoff": ("roll this dialogue into a fresh one with a digest", "migrate us to a clean thread carrying a synopsis"),
    "/doctor": ("this dialogue is wedged, mend it", "the assistant is going in circles, diagnose that"),
    "/verify": ("have the local model fact-check your previous reply", "double-check your preceding answer offline"),
    "/quota": ("what is my remaining allotment", "how close am i to the ceiling on calls"),
    "/ps": ("which workers are alive at the moment", "enumerate whatever is executing in the background"),
    "/log": ("scroll back through our dialogue", "reprint every exchange from the top"),
    "/history": ("chronicle of jobs from the past few days", "previous invocations across my repositories"),
    "/cost": ("tally up what i paid today", "what did the models charge me so far"),
    "/cancel": ("halt that answer midway", "nevermind, abandon the reply in progress"),
    "/retry": ("give my question another go", "fire off the same ask once more"),
    "/new": ("a blank slate dialogue", "kick off an empty conversation thread from scratch"),
    "/clear": ("tidy up the visible terminal area", "erase everything printed on the display"),
    "/help": ("what am i able to do here", "remind me of the available keywords"),
    "/quit": ("i am done, close the program", "goodbye, shut everything off"),
    "/open": ("pop the file you altered open in vim", "launch my text editor on the touched source"),
    "/f": ("hunt for a filename in this repository", "which directory holds that source"),
    "/pin": ("always include this document alongside my asks", "attach these notes permanently"),
    "/diet": ("how much did trimming the context shave off", "tell me the compression gains"),
    "/allow": ("go ahead with the step that was refused", "approve that rejected tool invocation"),
    "/why": ("which assertions are unsupported", "point out the claims lacking proof"),
    "/check": ("rerun my configured sanity command", "kick the post-compile verification again"),
}

HO_MISSING_VERBS = ("duplicate", "compress", "archive", "chmod", "zip up", "copy over", "unpack", "rename to")
HO_MISSING_TARGETS = ("", "the attachment", "said document", "the item", "the source")
HO_AMBIGUOUS_VERBS = ("streamline", "polish", "massage", "smooth over", "sort", "rejig")
HO_AMBIGUOUS_OBJECTS = ("the bits we touched", "yesterday's leftovers", "the weird part", "all of that", "the bit you know about")
HO_AMBIGUOUS_EXTRAS = ("", "a little", "more or less", "you know how", "somewhat")
HO_UNSUPPORTED = (
    "rent a car in {place}",
    "water my {plant}",
    "find a dentist near {place}",
    "check the {sport} score",
    "renew my {doc}",
    "get a haircut appointment in {place}",
)
HO_UNSUPPORTED_SLOTS = {
    "place": ("Lisbon", "Osaka", "Hue", "Denver", "Nairobi"),
    "plant": ("tomatoes", "orchids", "bonsai"),
    "sport": ("football", "tennis", "cricket"),
    "doc": ("passport", "driving permit", "gym membership"),
}
HO_CLOUD = (
    "ssh into {host} and restart the daemon",
    "provision a vm in {region}",
    "roll back the {region} deployment remotely",
    "pull {metric} from cloudwatch",
    "invalidate the cdn on {host}",
    "grab {metric} from grafana for {region}",
)
HO_CLOUD_SLOTS = {
    "host": ("edge-01", "bastion", "gpu-node-7"),
    "region": ("eu-north", "ap-south", "us-west-2"),
    "metric": ("5xx spikes", "disk pressure", "cold starts"),
}
HO_PREFIXES = ("would you ", "go ahead and ")
HO_SUFFIXES = (" when you can", " if possible")


def _vary(rng: random.Random, prompt: str, prefix: bool = True) -> str:
    """Natural variation shared by every bucket so style is not a label shortcut; requests that are
    questions or noun phrases (commands, local Q&A) only get the suffix."""
    if prefix and rng.random() < 0.3:
        prompt = rng.choice(HO_PREFIXES) + prompt
    if rng.random() < 0.3:
        prompt = prompt + rng.choice(HO_SUFFIXES)
    return prompt


def _route_local(rng: random.Random) -> tuple[str, str]:
    kind = rng.randrange(5)
    if kind == 0:
        prompt = rng.choice(HO_GREETINGS)
    elif kind == 1:
        tpl = rng.choice(("what's the idea behind {t}", "give me an intuition for {t}", "summarise {t} in two sentences", "eli5 {t}"))
        prompt = _vary(rng, tpl.format(t=rng.choice(HO_TOPICS)), prefix=False)
    elif kind == 2:
        a, b = rng.sample(HO_TOPICS, 2)
        prompt = _vary(rng, f"{a} versus {b}: pros and cons", prefix=False)
    elif kind == 3:
        prompt = _vary(rng, f"need a regular expression for {rng.choice(HO_REGEX_TARGETS)}", prefix=False)
    else:
        prompt = _vary(rng, f"how would you say goodbye in {rng.choice(HO_LANGS)}", prefix=False)
    return prompt, canonicalize_decision("route", "light", "local")


def _route_cheap(rng: random.Random) -> tuple[str, str]:
    tpl = rng.choice((
        "correct one misspelled word in {f}",
        "fix indentation of {f}",
        "cat {f}",
        "sort the imports of {f}",
        "add a short header to {f}",
        "print out {f}",
    ))
    return _vary(rng, tpl.format(f=rng.choice(HO_FILES))), canonicalize_decision("route", "light", "cheap")


def _route_routine(rng: random.Random) -> tuple[str, str]:
    tpl = rng.choice((
        "make {f} tolerate missing fields",
        "cover the {m} with integration specs",
        "get the broken spec in {f} passing",
        "teach the {m} to emit structured events",
        "rework the null handling inside {f}",
        "give the {m} a configurable deadline",
    ))
    prompt = tpl.format(f=rng.choice(HO_FILES), m=rng.choice(HO_MODULES))
    return _vary(rng, prompt), canonicalize_decision("route", "routine", "cloud")


def _route_complex(rng: random.Random) -> tuple[str, str]:
    tpl = rng.choice((
        "rethink how the {m} scales under heavy load",
        "untangle the threading problems spread through {f}",
        "draft a phased rollout for rewriting the {m}",
        "chase down the leak behind recurring {f} outages",
        "propose a new data model for the {m}",
        "hunt a heisenbug spanning {f} and the {m}",
    ))
    prompt = tpl.format(f=rng.choice(HO_FILES), m=rng.choice(HO_MODULES))
    return _vary(rng, prompt), canonicalize_decision("route", "complex", "cloud")


def _command(rng: random.Random, cmd: str | None = None) -> tuple[str, str]:
    cmd = cmd or rng.choice(SLASH_COMMANDS)
    prompt = _vary(rng, rng.choice(HO_COMMAND_PHRASES[cmd]), prefix=False)
    return prompt, canonicalize_decision("command", "light", "local", command=cmd)


def _abstain(rng: random.Random, reason: str | None = None) -> tuple[str, str]:
    reason = reason or rng.choice(ABSTAIN_REASONS)
    if reason == "missing_argument":
        prompt, tier = f"{rng.choice(HO_MISSING_VERBS)} {rng.choice(HO_MISSING_TARGETS)}".strip(), "light"
    elif reason == "ambiguous_request":
        prompt = f"{rng.choice(HO_AMBIGUOUS_VERBS)} {rng.choice(HO_AMBIGUOUS_OBJECTS)} {rng.choice(HO_AMBIGUOUS_EXTRAS)}"
        prompt, tier = prompt.strip(), "routine"
    elif reason == "unsupported_task":
        tpl = rng.choice(HO_UNSUPPORTED)
        prompt = tpl.format(**{k: rng.choice(v) for k, v in HO_UNSUPPORTED_SLOTS.items() if f"{{{k}}}" in tpl})
        tier = "light"
    else:
        tpl = rng.choice(HO_CLOUD)
        prompt = tpl.format(**{k: rng.choice(v) for k, v in HO_CLOUD_SLOTS.items() if f"{{{k}}}" in tpl})
        tier = "complex"
    return _vary(rng, prompt), canonicalize_decision("abstain", tier, "escalate", reason=reason)


BUILDERS: tuple[tuple[str, float, Callable[..., tuple[str, str]]], ...] = (
    ("route_local", 0.16, _route_local),
    ("route_cheap", 0.14, _route_cheap),
    ("route_routine", 0.16, _route_routine),
    ("route_complex", 0.14, _route_complex),
    ("command", 0.20, _command),
    ("abstain", 0.20, _abstain),
)


def generate_heldout(n: int = 300, seed: int = HELDOUT_SEED, exclude: set[str] | None = None) -> list[dict[str, Any]]:
    """``n`` unique held-out rows with the same bucket quotas as the generator's OOD split."""
    rng = random.Random(seed)
    seen = set(exclude or ())
    quotas = gen._allocate_quotas(list(BUILDERS), n)
    rows: list[dict[str, Any]] = []
    for name, _, fn in BUILDERS:
        got, attempts = 0, 0
        while got < quotas[name]:
            attempts += 1
            if attempts > max(200, quotas[name] * 40):
                raise RuntimeError(f"held-out bucket {name!r} exhausted: {got}/{quotas[name]}")
            if name == "abstain":  # stratified, as in the generator, so every reason and command is scored
                prompt, target = fn(rng, ABSTAIN_REASONS[got % len(ABSTAIN_REASONS)])
            elif name == "command":
                prompt, target = fn(rng, SLASH_COMMANDS[got % len(SLASH_COMMANDS)])
            else:
                prompt, target = fn(rng)
            key = gen._normalize(prompt)
            if not key or key in seen:
                continue
            seen.add(key)
            rows.append({"input": prompt, "target": target, "bucket": name})
            got += 1
    rng.shuffle(rows)
    return rows


# --- automated disjointness check ---

def _pool_strings(module: Any, prefixes: tuple[str, ...]) -> set[str]:
    out: set[str] = set()

    def walk(v: Any) -> None:
        if isinstance(v, str):
            if v.strip():
                out.add(gen._normalize(v))
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, (tuple, list)):
            for x in v:
                walk(x)

    for name in dir(module):
        if name.isupper() and name.startswith(prefixes):
            walk(getattr(module, name))
    return out


def _words(text: str) -> frozenset[str]:
    return frozenset(gen._normalize(text).split())


def _has_neighbour(target: frozenset[str], pool: list[frozenset[str]], thr: float) -> bool:
    for p in pool:
        u = len(target | p)
        if u and len(target & p) / u >= thr:
            return True
    return False


def stream_prompts(data_dir: str | Path, seeds: tuple[int, ...] = (0, 1, 2), rounds: int = 8, per_round: int = 200,
                   drift_per_round: float = 0.15, drift_max: float = 0.6) -> set[str]:
    """Every prompt the loop's work stream emits for these seeds (LoopConfig defaults)."""
    from tool_lm.loop.stream import WorkStream, load_split

    exclude = {gen._normalize(r["input"]) for n in ("val", "test_id", "test_ood") for r in load_split(data_dir, n)}
    out: set[str] = set()
    for s in seeds:
        ws = WorkStream(exclude, random.Random(s), drift_per_round, drift_max)
        out |= {gen._normalize(it["input"]) for r in range(1, rounds + 1) for it in ws.sample(r, per_round)}
    return out


def disjointness_report(rows: list[dict[str, Any]], data_dir: str | Path = gen.DEFAULT_DATA_DIR,
                        stream_seeds: tuple[int, ...] = (0, 1, 2)) -> dict[str, Any]:
    from tool_lm.loop.stream import load_split

    pools_stream = _pool_strings(gen, ("ID_", "OOD_", "ABSTAIN_", "COMMAND_PHRASES"))
    pools_ho = _pool_strings(sys.modules[__name__], ("HO_",))
    splits = {n: load_split(data_dir, n) for n in ("train", "val", "test_id", "test_ood")}
    ho_norm = [gen._normalize(r["input"]) for r in rows]
    exact = {n: sorted(set(ho_norm) & {gen._normalize(r["input"]) for r in rs}) for n, rs in splits.items()}
    stream = stream_prompts(data_dir, stream_seeds)
    exact["stream"] = sorted(set(ho_norm) & stream)
    train_w = [_words(r["input"]) for r in splits["train"]]
    stream_w = [_words(p) for p in stream]
    ood_w = [_words(r["input"]) for r in splits["test_ood"]]
    ho_w = [_words(p) for p in ho_norm]
    seen_vocab = set().union(*train_w, *stream_w)
    tokens = [w for ws in ho_w for w in ws]
    return {
        "n": len(rows),
        "stream_seeds": list(stream_seeds),
        "stream_unique_prompts": len(stream),
        "pool_overlap": sorted(pools_ho & pools_stream),
        "exact_overlap": {k: len(v) for k, v in exact.items()},
        "neighbour_j": NEIGHBOUR_J,
        "neighbour_in_train": sum(_has_neighbour(w, train_w, NEIGHBOUR_J) for w in ho_w),
        "neighbour_in_stream": sum(_has_neighbour(w, stream_w, NEIGHBOUR_J) for w in ho_w),
        "neighbour_in_test_ood": sum(_has_neighbour(w, ood_w, NEIGHBOUR_J) for w in ho_w),
        "unseen_token_share": round(sum(w not in seen_vocab for w in tokens) / max(1, len(tokens)), 4),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Write the loop's held-out OOD split and check it is disjoint from the stream.")
    p.add_argument("--data-dir", default=gen.DEFAULT_DATA_DIR)
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--seed", type=int, default=HELDOUT_SEED)
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    from tool_lm.loop.stream import load_split

    d = Path(args.data_dir)
    exclude = {gen._normalize(r["input"]) for n in ("train", "val", "test_id", "test_ood") for r in load_split(d, n)}
    rows = generate_heldout(args.n, args.seed, exclude)
    report = disjointness_report(rows, d)
    print(json.dumps(report, indent=2))
    if args.check_only:
        return
    gen._write_jsonl(d / f"{HELDOUT_SPLIT}.jsonl", rows)
    manifest = {"seed": args.seed, "n": args.n, "summary": gen._summarize(rows), "disjointness": report}
    (d / f"{HELDOUT_SPLIT}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
