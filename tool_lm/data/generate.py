"""Deterministic, zero-leakage synthetic dataset generator for RAT front-door routing/command LM.

Grounded in:
- rat/lanes.py (local=ollama, cheap=agy-cheap, cloud=agy-claude|agy-gemini|claude, escalate)
- rat/routing.py (local-first triage, cheap light fallback, repo tasks -> cloud)
- rat/resource_policy.py (light | routine | complex tiers)
- rat/intent.py (standalone concept QA/greeting vs repo references)
- rat/commands/table.py (unambiguous RAT slash commands)

OOD split uses disjoint template phrasings AND disjoint entity/topic/file pools so
generalization is tested honestly without memorization.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from tool_lm.data.schema import (
    ABSTAIN_REASONS,
    SLASH_COMMANDS,
    canonicalize_decision,
)

# --- Disjoint entity / topic / file pools (ID vs OOD) ---

ID_TOPICS = (
    "binary search", "hash table", "event loop", "tcp handshake", "mutex",
    "deadlock", "memoization", "gradient descent", "attention mechanism",
    "dependency injection", "git rebase", "docker layer", "http status 429",
    "json web token", "sql index", "foreign key", "recursion", "tail call",
    "polymorphism", "coroutine", "semantic versioning", "idempotency",
    "rate limiting", "circuit breaker", "bloom filter", "lru cache",
)
OOD_TOPICS = (
    "consistent hashing", "raft consensus", "copy on write", "b-tree split",
    "rope embedding", "swiglu activation", "vector clock", "bloom join",
    "skip list", "trie compression", "optimistic locking", "backpressure",
    "zero copy io", "trie lookup", "kv cache", "flash attention",
)

ID_FILES = (
    "src/app.py", "src/auth.py", "src/parser.py", "src/config.py", "src/db.py",
    "src/router.py", "src/cache.py", "src/utils.py", "tests/test_auth.py",
    "tests/test_parser.py", "tests/test_api.py", "rat/lanes.py", "rat/routing.py",
    "rat/intent.py", "rat/shell.py", "rat/engine.py", "README.md", "pyproject.toml",
    "app/main.ts", "app/server.ts", "lib/client.go", "core/worker.rs",
)
OOD_FILES = (
    "pkg/scheduler.py", "pkg/ledger.py", "internal/metrics.go", "services/billing.ts",
    "modules/indexer.rs", "tests/test_scheduler.py", "tests/test_billing.py",
    "docs/architecture.md", "rat/watcher.py", "rat/worktree.py", "config/prod.yaml",
)

ID_MODULES = (
    "login handler", "auth middleware", "config loader", "query builder",
    "token parser", "session manager", "retry loop", "batch writer",
    "webhook endpoint", "cache layer", "metrics collector", "job runner",
)
OOD_MODULES = (
    "billing pipeline", "quota tracker", "stream decoder", "lock manager",
    "audit logger", "event dispatcher", "state machine", "rate governor",
)

ID_LANGS = ("Spanish", "French", "Vietnamese", "Japanese", "German")
OOD_LANGS = ("Korean", "Italian", "Portuguese", "Thai")

ID_GREETINGS = ("hi", "hello", "hey", "yo", "thanks", "thank you", "thx", "ping", "xin chao", "chao ban")
OOD_GREETINGS = ("good morning", "sup", "cam on", "hey there", "greetings", "cheers")

ID_REGEX_TARGETS = ("email address", "iso date", "ipv4 address", "hex color", "url slug")
OOD_REGEX_TARGETS = ("semver tag", "uuid v4", "phone number", "cron field")

# --- Unambiguous RAT slash command phrasings (ID vs OOD) ---

COMMAND_PHRASES_ID: dict[str, tuple[str, ...]] = {
    "/status": ("show status", "check status", "agents and quota at a glance"),
    "/diff": ("show diff", "see what changed", "print the last diff"),
    "/undo": ("undo last turn", "revert last edit", "roll back the last changes"),
    "/review": ("review the diff", "check current diff for bugs", "code review my changes"),
    "/commit": ("write a commit message", "draft commit message from staged diff", "commit msg please"),
    "/prdraft": ("draft a pr", "write pr title and body", "prepare pull request description"),
    "/health": ("check chat health", "how healthy is this context", "context health status"),
    "/trim": ("trim old tool output", "drop old tool output", "shrink chat tool logs"),
    "/rewind": ("rewind last turn", "remove the last turn", "step back one turn"),
    "/handoff": ("handoff this chat", "summarize into a fresh chat", "start fresh handoff"),
    "/doctor": ("run chat doctor", "fix stuck chat", "diagnose looping chat"),
    "/verify": ("verify last answer", "check last reply with ollama", "triple check last answer"),
    "/quota": ("check quota", "how much quota is left", "show quota resets"),
    "/ps": ("list running chats", "show active agent processes", "what is running now"),
    "/log": ("show earlier turns", "read the chat log", "view previous turns"),
    "/history": ("show run history", "last 10 runs across projects", "recent run history"),
    "/cost": ("show daily cost", "how much did I spend", "token spend report"),
    "/cancel": ("cancel running turn", "stop current turn", "abort the active run"),
    "/retry": ("retry last prompt", "send last prompt again", "rerun previous message"),
    "/new": ("new chat", "start a fresh chat", "open a new conversation"),
    "/clear": ("clear screen", "wipe the terminal screen", "clear terminal"),
    "/help": ("show help", "list commands", "how do I use rat"),
    "/quit": ("quit rat", "exit the shell", "close rat"),
    "/open": ("open changed file", "open last file in editor", "launch editor on file"),
    "/f": ("find a project file", "fuzzy find file", "locate file in repo"),
    "/pin": ("pin files to prompt", "attach notes to next turn", "select pinned files"),
    "/diet": ("show tokens saved", "token diet stats", "check diet savings"),
    "/allow": ("allow blocked action", "approve what agy blocked", "grant blocked tool"),
    "/why": ("show unverified claims", "why was that flagged", "check backed claims"),
    "/check": ("run post-build check", "show last check command", "run test check"),
}

COMMAND_PHRASES_OOD: dict[str, tuple[str, ...]] = {
    "/status": ("overview of runtimes and usage", "status summary please"),
    "/diff": ("display working tree changes", "inspect modified lines"),
    "/undo": ("take back previous file edits", "discard last turn modifications"),
    "/review": ("spot bugs in the current patch", "audit my uncommitted changes"),
    "/commit": ("generate git commit msg from staged", "suggest commit message for diff"),
    "/prdraft": ("compose pull request summary", "generate pr body for this branch"),
    "/health": ("is my context window overloaded", "inspect conversation health"),
    "/trim": ("prune verbose tool outputs", "strip old tool results from context"),
    "/rewind": ("pop the latest turn from history", "undo the last turn in memory"),
    "/handoff": ("compact session and continue fresh", "carry summary to new chat"),
    "/doctor": ("repair this broken session", "heal looping conversation"),
    "/verify": ("cross-check prior response locally", "re-verify answer via ollama"),
    "/quota": ("remaining usage limits", "when does quota reset"),
    "/ps": ("running background agent jobs", "show live worker processes"),
    "/log": ("dump past messages in full", "inspect transcript turns"),
    "/history": ("past executions log", "recent runs across repos"),
    "/cost": ("dollar usage breakdown", "daily model spend"),
    "/cancel": ("halt in-flight generation", "kill current turn"),
    "/retry": ("re-submit my last request", "repeat previous prompt"),
    "/new": ("create blank chat session", "begin another thread"),
    "/clear": ("reset terminal display", "blank the screen"),
    "/help": ("display command reference", "show keyboard shortcuts and help"),
    "/quit": ("terminate rat session", "leave the app"),
    "/open": ("edit the modified file", "open source file in $EDITOR"),
    "/f": ("search repo filenames", "browse for a file here"),
    "/pin": ("include reference notes next turn", "manage pinned context"),
    "/diet": ("how many tokens were saved", "report compression savings"),
    "/allow": ("unblock denied tool call", "permit the blocked command"),
    "/why": ("inspect unsupported statements", "list claims without evidence"),
    "/check": ("execute configured check cmd", "verify build command result"),
}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _sample_route_local(rng: random.Random, ood: bool) -> tuple[str, str]:
    topics = OOD_TOPICS if ood else ID_TOPICS
    langs = OOD_LANGS if ood else ID_LANGS
    greetings = OOD_GREETINGS if ood else ID_GREETINGS
    regex_t = OOD_REGEX_TARGETS if ood else ID_REGEX_TARGETS
    kind = rng.randrange(5)
    if kind == 0:
        prompt = rng.choice(greetings)
        if not ood and rng.random() < 0.3:
            prompt = prompt + rng.choice(("!", ".", "?"))
    elif kind == 1:
        t = rng.choice(topics)
        templates = (
            ("what is {t}?", "define {t}", "briefly explain {t}")
            if ood
            else ("explain {t}", "how does {t} work?", "what is {t}", "why does {t} matter?")
        )
        prompt = rng.choice(templates).format(t=t)
    elif kind == 2:
        t1, t2 = rng.sample(topics, 2)
        tpl = "compare {a} and {b}" if ood else "difference between {a} and {b}"
        prompt = tpl.format(a=t1, b=t2)
    elif kind == 3:
        r = rng.choice(regex_t)
        tpl = "write a regex matching {r}" if ood else "regex for {r}"
        prompt = tpl.format(r=r)
    else:
        lang = rng.choice(langs)
        tpl = "translate hello world into {l}" if ood else "translate good night to {l}"
        prompt = tpl.format(l=lang)
    return prompt, canonicalize_decision("route", "light", "local")


def _sample_route_cheap(rng: random.Random, ood: bool) -> tuple[str, str]:
    files = OOD_FILES if ood else ID_FILES
    f = rng.choice(files)
    templates = (
        (
            "fix typo in {f}",
            "fix spelling in {f}",
            "add docstring to {f}",
            "add brief comment in {f}",
            "remove unused import in {f}",
            "remove dead import in {f}",
            "fix whitespace in {f}",
            "trim trailing spaces in {f}",
            "read {f}",
            "show {f}",
            "lint {f}",
            "one-line comment fix in {f}",
            "run formatter on {f}",
        )
        if not ood
        else (
            "clean trailing spaces in {f}",
            "correct spelling mistake in {f}",
            "format {f}",
            "list {f}",
            "view {f}",
            "drop dead import in {f}",
        )
    )
    prompt = rng.choice(templates).format(f=f)
    if not ood and rng.random() < 0.55:
        prompt = rng.choice(("", "please ", "can you ", "just ", "quick: ")) + prompt + rng.choice(("", " please", " now", " for me"))
    return prompt.strip(), canonicalize_decision("route", "light", "cheap")


def _sample_route_routine(rng: random.Random, ood: bool) -> tuple[str, str]:
    files = OOD_FILES if ood else ID_FILES
    mods = OOD_MODULES if ood else ID_MODULES
    f = rng.choice(files)
    m = rng.choice(mods)
    templates = (
        (
            "update {f} to handle empty input",
            "add unit tests for {f}",
            "fix the failing test in {f}",
            "implement validation in the {m}",
            "add error logging to {f}",
            "run pytest on {f}",
            "wire the {m} into {f}",
            "patch timeout bug in the {m}",
        )
        if not ood
        else (
            "extend {f} to accept optional flag",
            "write test coverage for {m}",
            "repair assertion error inside {f}",
            "add retry support in {m}",
            "update return type in {f}",
            "check why the {m} fails on nil",
        )
    )
    prompt = rng.choice(templates).format(f=f, m=m)
    if not ood and rng.random() < 0.5:
        prompt = rng.choice(("", "please ", "can you ", "help me ")) + prompt + rng.choice(("", " please", " now"))
    return prompt.strip(), canonicalize_decision("route", "routine", "cloud")


def _sample_route_complex(rng: random.Random, ood: bool) -> tuple[str, str]:
    files = OOD_FILES if ood else ID_FILES
    mods = OOD_MODULES if ood else ID_MODULES
    f = rng.choice(files)
    m = rng.choice(mods)
    templates = (
        (
            "refactor the {m} across the repo",
            "debug race condition in {f}",
            "design architecture for {m}",
            "investigate root cause of crash in {m}",
            "plan migration of {f} to async",
            "migrate {f} to new interface",
            "optimize memory usage across files in {m}",
            "security audit of the {m} and {f}",
            "redesign concurrency model for {m}",
            "investigate slowdown in {f}",
            "architect multi-step workflow for {m}",
        )
        if not ood
        else (
            "architect a replacement for the {m}",
            "root-cause deadlock affecting {f}",
            "plan full refactor across the codebase for {m}",
            "migrate {m} storage schema safely",
            "investigate intermittent latency spike in {f}",
            "audit security boundaries across project {m}",
        )
    )
    prompt = rng.choice(templates).format(f=f, m=m)
    if not ood and rng.random() < 0.5:
        prompt = rng.choice(("", "please ", "can you ", "help ")) + prompt + rng.choice(("", " carefully", " end to end"))
    return prompt.strip(), canonicalize_decision("route", "complex", "cloud")


def _sample_command(rng: random.Random, ood: bool) -> tuple[str, str]:
    table = COMMAND_PHRASES_OOD if ood else COMMAND_PHRASES_ID
    cmd = rng.choice(SLASH_COMMANDS)
    if not ood and rng.random() < 0.25:
        prompt = cmd
    else:
        prompt = rng.choice(table[cmd])
        if not ood and rng.random() < 0.7:
            prompt = rng.choice(("", "please ", "can you ", "rat ")) + prompt + rng.choice(("", " please", " now", " for me"))
    return prompt.strip(), canonicalize_decision("command", "light", "local", command=cmd)


# --- Disjoint abstain slot pools (ID vs OOD) for hard boundary coverage ---

ABSTAIN_MISSING_VERBS_ID = (
    "open", "edit", "run pytest on", "rename", "pin", "allow",
    "check", "patch", "lint", "read", "show", "format",
)
ABSTAIN_MISSING_VERBS_OOD = (
    "view", "apply patch to", "delete", "revert", "inspect", "debug",
    "update", "fix typo in", "add docstring to", "move",
)
ABSTAIN_MISSING_TARGETS_ID = (
    "", "the file", "that file", "the module", "a test", "the script",
    "this one", "the other file", "the config", "that handler", "something",
)
ABSTAIN_MISSING_TARGETS_OOD = (
    "", "the target", "that doc", "whichever file", "the class",
    "the helper", "that route", "the service file",
)

ABSTAIN_AMBIGUOUS_VERBS_ID = (
    "fix", "update", "refactor", "clean up", "optimize", "debug",
    "improve", "handle", "change", "finish", "do", "rework",
)
ABSTAIN_AMBIGUOUS_VERBS_OOD = (
    "adjust", "sort out", "tweak", "tidy", "deal with", "redo",
    "patch", "address", "resolve",
)
ABSTAIN_AMBIGUOUS_OBJECTS_ID = (
    "it", "that", "this", "the thing", "that one", "the broken part",
    "the failing bit", "what we talked about", "the earlier change",
    "the same issue", "everything here", "the slow part",
)
ABSTAIN_AMBIGUOUS_OBJECTS_OOD = (
    "that part", "the other piece", "this mess", "the stuff from before",
    "whatever broke", "the previous bit", "that problem",
)
ABSTAIN_AMBIGUOUS_EXTRAS_ID = (
    "", "like before", "the usual way", "properly", "a bit", "to be faster",
    "so it works", "to be cleaner", "same as yesterday",
)
ABSTAIN_AMBIGUOUS_EXTRAS_OOD = (
    "", "somehow", "nicely", "as expected", "like last time", "better",
)

ABSTAIN_UNSUPPORTED_ID = (
    "book a flight to {place}",
    "order {food} for delivery",
    "send an email to {person}",
    "transfer money to {account}",
    "post a tweet about {topic_s}",
    "play {media} on spotify",
    "buy {item} on amazon",
    "reserve a table at {place}",
    "call {person} right now",
    "set a reminder for {time}",
)
ABSTAIN_UNSUPPORTED_OOD = (
    "schedule a meeting with {person}",
    "buy groceries from {place}",
    "text {person} on whatsapp",
    "pay my {account} bill online",
    "book a hotel in {place}",
    "stream {media} on youtube",
    "order {food} near {place}",
    "message {person} on slack",
)
ABSTAIN_UNSUPPORTED_SLOTS_ID = {
    "place": ("Tokyo", "Berlin", "Hanoi", "London", "Paris", "downtown"),
    "food": ("pizza", "ramen", "sushi", "pho", "coffee", "tacos"),
    "person": ("my boss", "Mom", "Alex", "the team", "Sarah", "HR"),
    "account": ("savings", "checking", "credit card", "utility"),
    "topic_s": ("my launch", "the weather", "lunch", "my weekend"),
    "media": ("jazz music", "lo-fi beats", "a podcast", "rock playlist"),
    "item": ("a keyboard", "headphones", "new shoes", "a mug"),
    "time": ("tomorrow 9am", "friday evening", "next monday"),
}
ABSTAIN_UNSUPPORTED_SLOTS_OOD = {
    "place": ("Seoul", "Madrid", "Da Nang", "Austin", "Rome"),
    "food": ("burger", "banh mi", "pasta", "salad"),
    "person": ("my manager", "Dad", "Chris", "the client", "support"),
    "account": ("electric", "water", "rent", "internet"),
    "media": ("news clips", "ambient audio", "classical music"),
}

ABSTAIN_CLOUD_ID = (
    "search the web for {query}",
    "deploy {ref} to {env}",
    "fetch live github actions logs for {ref}",
    "open a browser and test {flow}",
    "query the {env} database for {query}",
    "push docker image for {ref} to registry",
    "scrape pricing from {site}",
    "rotate {env} api secret",
    "check live alerts in {env}",
    "download latest {query} from the internet",
)
ABSTAIN_CLOUD_OOD = (
    "check live server telemetry in {env}",
    "trigger ci release workflow for {ref}",
    "browse {site} and extract {query}",
    "tail live kubernetes pods in {env}",
    "run sql against the {env} replica for {query}",
    "publish {ref} package to pypi online",
    "fetch latest release notes from {site}",
)
ABSTAIN_CLOUD_SLOTS_ID = {
    "query": ("latest CVEs", "torch 3 release notes", "failed signups", "recent errors", "benchmark scores", "api docs"),
    "ref": ("this branch", "main", "release-v2", "the hotfix", "backend service", "worker image"),
    "env": ("production", "staging", "prod-us-east", "prod-eu", "live cluster"),
    "flow": ("checkout flow", "oauth login", "signup form", "billing page"),
    "site": ("competitor site", "vendor status page", "huggingface hub", "github releases"),
}
ABSTAIN_CLOUD_SLOTS_OOD = {
    "query": ("active outages", "billing anomalies", "python wheel hashes", "npm advisories"),
    "ref": ("feature-x", "canary-build", "gateway-service", "v3.1 tag"),
    "env": ("prod-apac", "live-db", "prod-k8s", "canary"),
    "site": ("status.openai.com", "pypi.org", "cloud console"),
}


def _sample_abstain(rng: random.Random, ood: bool, reason: str | None = None) -> tuple[str, str]:
    reason = reason or rng.choice(ABSTAIN_REASONS)
    if reason == "missing_argument":
        verbs = ABSTAIN_MISSING_VERBS_OOD if ood else ABSTAIN_MISSING_VERBS_ID
        targets = ABSTAIN_MISSING_TARGETS_OOD if ood else ABSTAIN_MISSING_TARGETS_ID
        v = rng.choice(verbs)
        t = rng.choice(targets)
        prompt = f"{v} {t}".strip()
        tier = "light"
    elif reason == "ambiguous_request":
        verbs = ABSTAIN_AMBIGUOUS_VERBS_OOD if ood else ABSTAIN_AMBIGUOUS_VERBS_ID
        objs = ABSTAIN_AMBIGUOUS_OBJECTS_OOD if ood else ABSTAIN_AMBIGUOUS_OBJECTS_ID
        extras = ABSTAIN_AMBIGUOUS_EXTRAS_OOD if ood else ABSTAIN_AMBIGUOUS_EXTRAS_ID
        prompt = f"{rng.choice(verbs)} {rng.choice(objs)} {rng.choice(extras)}".strip()
        tier = "routine"
    elif reason == "unsupported_task":
        templates = ABSTAIN_UNSUPPORTED_OOD if ood else ABSTAIN_UNSUPPORTED_ID
        slots = ABSTAIN_UNSUPPORTED_SLOTS_OOD if ood else ABSTAIN_UNSUPPORTED_SLOTS_ID
        tpl = rng.choice(templates)
        prompt = tpl.format(**{k: rng.choice(v) for k, v in slots.items() if f"{{{k}}}" in tpl})
        tier = "light"
    else:  # needs_cloud_tools
        templates = ABSTAIN_CLOUD_OOD if ood else ABSTAIN_CLOUD_ID
        slots = ABSTAIN_CLOUD_SLOTS_OOD if ood else ABSTAIN_CLOUD_SLOTS_ID
        tpl = rng.choice(templates)
        prompt = tpl.format(**{k: rng.choice(v) for k, v in slots.items() if f"{{{k}}}" in tpl})
        tier = "complex"

    # Mild natural variation matching the route buckets so style is not a shortcut.
    if rng.random() < 0.45:
        suffix = rng.choice((" please", " now", " asap", " for me") if not ood else (" pls", " quickly", " right now"))
        if not prompt.endswith(suffix.strip()):
            prompt = prompt + suffix
    if rng.random() < 0.30:
        prefix = rng.choice(("can you ", "please ", "hey ") if not ood else ("could you ", "kindly "))
        if not prompt.startswith(prefix):
            prompt = prefix + prompt
    return prompt.strip(), canonicalize_decision("abstain", tier, "escalate", reason=reason)


def _allocate_quotas(builders: list[tuple[str, float, Any]], target_n: int) -> dict[str, int]:
    total_w = sum(w for _, w, _ in builders)
    raw = [(n, target_n * w / total_w) for n, w, _ in builders]
    quotas = {n: int(val) for n, val in raw}
    rem = target_n - sum(quotas.values())
    for n, val in sorted(raw, key=lambda kv: kv[1] - int(kv[1]), reverse=True)[:rem]:
        quotas[n] += 1
    return quotas


def _generate_unique_pool(
    rng: random.Random,
    target_n: int,
    *,
    ood: bool,
    seen: set[str],
    include_abstain: bool,
) -> list[dict[str, Any]]:
    builders: list[tuple[str, float, Any]] = [
        ("route_local", 0.16, _sample_route_local),
        ("route_cheap", 0.14, _sample_route_cheap),
        ("route_routine", 0.16, _sample_route_routine),
        ("route_complex", 0.14, _sample_route_complex),
        ("command", 0.20, _sample_command),
    ]
    if include_abstain:
        builders.append(("abstain", 0.20, _sample_abstain))

    quotas = _allocate_quotas(builders, target_n)
    rows: list[dict[str, Any]] = []
    for name, _, fn in builders:
        need = quotas[name]
        got = 0
        max_attempts = max(200, need * 40)
        attempts = 0
        while got < need and attempts < max_attempts:
            attempts += 1
            if name == "abstain":
                reason = ABSTAIN_REASONS[got % len(ABSTAIN_REASONS)]
                prompt, target = fn(rng, ood, reason=reason)
            else:
                prompt, target = fn(rng, ood)
            key = _normalize(prompt)
            if not key or key in seen:
                continue
            seen.add(key)
            rows.append({"input": prompt, "target": target, "bucket": name})
            got += 1
        if got < need:
            raise RuntimeError(
                f"Bucket '{name}' ({'OOD' if ood else 'ID'}) exhausted: got {got}/{need} unique prompts."
            )
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    buckets = Counter(r["bucket"] for r in rows)
    actions = Counter(json.loads(r["target"])["action"] for r in rows)
    tiers = Counter(json.loads(r["target"])["tier"] for r in rows)
    lanes = Counter(json.loads(r["target"])["lane"] for r in rows)
    return {
        "n": len(rows),
        "buckets": dict(sorted(buckets.items())),
        "actions": dict(sorted(actions.items())),
        "tiers": dict(sorted(tiers.items())),
        "lanes": dict(sorted(lanes.items())),
    }


def generate_splits(
    out_dir: Path,
    *,
    seed: int = 42,
    n_train: int = 2400,
    n_val: int = 300,
    n_test_id: int = 300,
    n_test_ood: int = 300,
    include_abstain: bool = True,
) -> dict[str, Any]:
    rng = random.Random(seed)
    seen_all: set[str] = set()

    id_total = n_train + n_val + n_test_id
    id_rows = _generate_unique_pool(rng, id_total, ood=False, seen=seen_all, include_abstain=include_abstain)
    rng.shuffle(id_rows)

    if len(id_rows) < id_total:
        raise RuntimeError(f"ID pool exhausted: generated {len(id_rows)} unique prompts, need {id_total}.")

    train_rows = id_rows[:n_train]
    val_rows = id_rows[n_train : n_train + n_val]
    test_id_rows = id_rows[n_train + n_val : n_train + n_val + n_test_id]

    ood_rows = _generate_unique_pool(rng, n_test_ood, ood=True, seen=seen_all, include_abstain=include_abstain)
    if len(ood_rows) < n_test_ood:
        raise RuntimeError(f"OOD pool exhausted: generated {len(ood_rows)} unique prompts, need {n_test_ood}.")
    rng.shuffle(ood_rows)

    # Hard leakage assertion across every pair of splits.
    splits = {
        "train": train_rows,
        "val": val_rows,
        "test_id": test_id_rows,
        "test_ood": ood_rows,
    }
    norm_sets = {name: {_normalize(r["input"]) for r in rows} for name, rows in splits.items()}
    names = list(norm_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = norm_sets[names[i]] & norm_sets[names[j]]
            if overlap:
                raise RuntimeError(f"Data leakage detected between {names[i]} and {names[j]}: {len(overlap)} items")

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        _write_jsonl(out_dir / f"{name}.jsonl", rows)

    manifest = {
        "seed": seed,
        "include_abstain": include_abstain,
        "leakage_overlap": 0,
        "splits": {name: _summarize(rows) for name, rows in splits.items()},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Generate deterministic zero-leakage RAT routing/command datasets.")
    p.add_argument("--out-dir", type=str, default="tool_lm/data/splits")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-train", type=int, default=2400)
    p.add_argument("--n-val", type=int, default=300)
    p.add_argument("--n-test-id", type=int, default=300)
    p.add_argument("--n-test-ood", type=int, default=300)
    p.add_argument("--no-abstain", action="store_true")
    args = p.parse_args()

    manifest = generate_splits(
        Path(args.out_dir),
        seed=args.seed,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test_id=args.n_test_id,
        n_test_ood=args.n_test_ood,
        include_abstain=not args.no_abstain,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
