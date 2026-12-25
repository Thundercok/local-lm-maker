"""Labeling spec: what a company writes once so a teacher LM can label requests for its own small model.

Written from the ID data only (command meanings, routing rules). `audit_spec` reports any overlap between
the spec's words and words that occur only in test_ood, so the spec cannot smuggle OOD vocabulary in.
Each short label maps to exactly one canonical decision JSON.
"""

from __future__ import annotations

from tool_lm.data.schema import canonicalize_decision

COMMANDS: dict[str, str] = {
    "/status": "show current session status: agents, quota, runtime at a glance",
    "/diff": "show the local git diff, what lines changed",
    "/undo": "undo / revert the last edit or turn's file changes",
    "/review": "code review of the current diff, look for bugs",
    "/commit": "write a commit message from the staged diff",
    "/prdraft": "draft a pull request title and description",
    "/health": "check how full / healthy the chat context is",
    "/trim": "trim or shrink old tool output in the chat",
    "/rewind": "remove the last turn from the conversation, go back one turn",
    "/handoff": "summarize this chat and hand off to a fresh chat",
    "/doctor": "diagnose or fix a stuck or looping chat session",
    "/verify": "verify / double check the last answer with ollama",
    "/quota": "show remaining quota and when it resets",
    "/ps": "list running chats, agents, jobs, background tasks",
    "/log": "show the earlier turns / chat log / transcript of this chat",
    "/history": "show run history across projects, recent runs",
    "/cost": "show spend: today's cost, tokens spent",
    "/cancel": "cancel or stop the current running turn",
    "/retry": "retry / resend the last prompt",
    "/new": "start a new, fresh chat",
    "/clear": "clear the terminal screen",
    "/help": "show help and the list of commands",
    "/quit": "quit / exit rat, close the session",
    "/open": "open the changed file in the editor",
    "/f": "fuzzy find a file in the project",
    "/pin": "pin files or notes to the next prompt",
    "/diet": "show token diet stats: tokens saved",
    "/allow": "allow / approve an action or tool that was blocked",
    "/why": "show why claims got flagged as unverified",
    "/check": "run or show the configured post-build check",
}

OTHER: dict[str, str] = {
    "route_local": "chat that needs no repo: hi, hello, thanks, explain a concept, difference between two concepts, a regex, translate a phrase",
    "route_cheap": "tiny edit or read of ONE named file: fix typo/spelling/whitespace, trim trailing spaces, add a docstring or comment, remove an unused or dead import, lint, format, read or show the file. These stay route_cheap, never route_routine",
    "route_routine": "ordinary coding work scoped to ONE named file or ONE named module: add tests, fix a failing test, handle empty input, add validation or error logging, run pytest on a named file, patch a bug (even a timeout bug) in one module, wire one module into a file. The verb does not matter if the work stays in that one file or module and is bigger than a tiny edit",
    "route_complex": "large, cross-cutting or risky work: refactor across the repo, debug a race condition or deadlock, design or redesign architecture, root cause of a crash, migrate to async or a new interface, security audit, optimize memory across files, investigate a slowdown. Needs one of these kinds of work, not just a named module",
    "abstain:missing_argument": "a coding action on a thing named only with a generic noun (the file, that file, the module, a test, the script, the config, that handler) or with nothing at all, so we do not know WHICH one (e.g. 'edit the file', 'run pytest on a test', 'open'). The action itself is clear",
    "abstain:ambiguous_request": "vague about WHAT to change: a vague verb with a pronoun or vague phrase instead of a file name (it, that, this, the thing, the broken part, the earlier change, everything here), e.g. 'fix it', 'improve the earlier change', 'clean up the slow part'",
    "abstain:unsupported_task": "not a coding-assistant task: book flights, order food, send email, buy things, call someone, reminders, music",
    "abstain:needs_cloud_tools": "needs the internet or live systems: search the web, deploy, live logs or alerts, production database, browser tests, rotate secrets, download from the internet",
}

LABELS: tuple[str, ...] = tuple(OTHER) + tuple(COMMANDS)


def label_to_target(label: str) -> str:
    if label in COMMANDS:
        return canonicalize_decision("command", "light", "local", command=label)
    if label == "route_local":
        return canonicalize_decision("route", "light", "local")
    if label == "route_cheap":
        return canonicalize_decision("route", "light", "cheap")
    if label == "route_routine":
        return canonicalize_decision("route", "routine", "cloud")
    if label == "route_complex":
        return canonicalize_decision("route", "complex", "cloud")
    if label.startswith("abstain:"):
        reason = label.split(":", 1)[1]
        tier = {"missing_argument": "light", "ambiguous_request": "routine", "unsupported_task": "light", "needs_cloud_tools": "complex"}[reason]
        return canonicalize_decision("abstain", tier, "escalate", reason=reason)
    raise ValueError(f"unknown label {label!r}")


def target_to_label(target: str) -> str:
    import json

    t = json.loads(target)
    if t["action"] == "command":
        return t["command"]
    if t["action"] == "abstain":
        return f"abstain:{t['reason']}"
    return {("light", "local"): "route_local", ("light", "cheap"): "route_cheap", ("routine", "cloud"): "route_routine", ("complex", "cloud"): "route_complex"}[(t["tier"], t["lane"])]


def spec_text() -> str:
    lines = [
        "You label requests typed into RAT, a terminal coding assistant. Pick exactly ONE label.",
        "",
        "Slash-command labels (the user wants this built-in action):",
    ]
    lines += [f"{k}  = {v}" for k, v in COMMANDS.items()]
    lines += ["", "Other labels:"]
    lines += [f"{k}  = {v}" for k, v in OTHER.items()]
    lines += [
        "",
        "Rules: a request naming a specific file or module is never missing_argument. "
        "A request that only says 'the file', 'the script', 'that handler', 'something' or 'this one' instead of a name is missing_argument, even if its verb is open, check, lint, allow or pin. "
        "route_complex is only for large, cross-cutting or risky work; ordinary work in one named module or file is route_routine. "
        "Generic noun (the file, the module) -> missing_argument; pronoun or vague phrase (it, that, the thing) -> ambiguous_request. "
        "Prefer a slash-command label when the request asks for that built-in action. "
        "Answer with the label only.",
    ]
    return "\n".join(lines)
