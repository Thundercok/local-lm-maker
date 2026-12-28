"""Task 2 (stage 16): a local desktop assistant maps a request to one strict JSON tool call with argument slots.

Synthetic, rule-based. There are no real Agent P tool-call logs on this machine, so every label comes from
the rules below (the "company's spec"). Output, canonical form (keys: tool, args; args sorted):

    {"tool":"set_timer","args":{"label":"tea","minutes":10}}
    {"tool":"abstain","args":{"reason":"missing_argument"}}

10 tools, required + optional slots, 3 abstain reasons. Slot values are copied verbatim from the request
(numbers become JSON numbers). Splits: train and val use the train templates (val has its own slot values);
test uses new leading verbs, new templates and new slot values (template-disjoint).
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from typing import Any

# tool -> (required slots, optional slots)
TOOLS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "open_file": (("path",), ()),
    "search_files": (("query",), ("folder",)),
    "set_timer": (("minutes",), ("label",)),
    "create_event": (("title", "day"), ("time",)),
    "set_reminder": (("text", "day"), ("time",)),
    "create_note": (("title",), ("folder",)),
    "open_app": (("app",), ()),
    "set_volume": (("level",), ()),
    "move_file": (("path", "folder"), ()),
    "convert_units": (("value", "from_unit", "to_unit"), ()),
}
REASONS = ("missing_argument", "ambiguous_request", "out_of_scope")
INT_SLOTS = {"minutes", "level"}
NUM_SLOTS = {"value"}
SLOTS = sorted({s for r, o in TOOLS.values() for s in r + o})
LABELS = sorted(TOOLS) + [f"abstain:{r}" for r in REASONS]


def canon(tool: str, args: dict[str, Any]) -> str:
    return json.dumps({"tool": tool, "args": {k: args[k] for k in sorted(args)}}, ensure_ascii=True, separators=(",", ":"))


def abstain(reason: str) -> str:
    return canon("abstain", {"reason": reason})


@dataclass(frozen=True)
class Check:
    valid_json: bool
    valid_schema: bool
    obj: dict[str, Any] | None


def validate(text: str) -> Check:
    try:
        obj = json.loads(text)
    except Exception:
        return Check(False, False, None)
    ok = isinstance(obj, dict) and set(obj) == {"tool", "args"} and isinstance(obj.get("args"), dict)
    if not ok:
        return Check(True, False, obj if isinstance(obj, dict) else None)
    tool, args = obj["tool"], obj["args"]
    if tool == "abstain":
        return Check(True, set(args) == {"reason"} and args["reason"] in REASONS, obj)
    if tool not in TOOLS:
        return Check(True, False, obj)
    req, opt = TOOLS[tool]
    good = set(req) <= set(args) <= set(req) | set(opt)
    for k, v in args.items():
        if k in INT_SLOTS:
            good &= isinstance(v, int) and not isinstance(v, bool)
        elif k in NUM_SLOTS:
            good &= isinstance(v, (int, float)) and not isinstance(v, bool)
        else:
            good &= isinstance(v, str) and v.strip() != ""
    return Check(True, bool(good), obj)


def label_of(obj: dict[str, Any] | None) -> str | None:
    if not obj or not isinstance(obj, dict):
        return None
    if obj.get("tool") == "abstain":
        a = obj.get("args")
        return f"abstain:{a.get('reason')}" if isinstance(a, dict) else None
    t = obj.get("tool")
    return t if isinstance(t, str) else None


def num(s: str) -> int | float:
    return int(s) if re.fullmatch(r"\d+", s) else float(s)


# ---------------------------------------------------------------- tokens and slot spans (for the tagger)
TOKEN_RE = re.compile(r"[\w./:@-]+|[^\w\s]")


def tokens(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def value_text(v: Any) -> str:
    return str(v)


def align(text: str, args: dict[str, Any]) -> list[str] | None:
    """BIO tags over tokens(text), or None when a slot value is not a whole-token span of the text."""
    toks = tokens(text)
    low = [t[0].lower() for t in toks]
    tags = ["O"] * len(toks)
    for slot, v in sorted(args.items(), key=lambda kv: -len(value_text(kv[1]))):
        vt = [t[0].lower() for t in tokens(value_text(v))]
        found = False
        for i in range(len(toks) - len(vt) + 1):
            if low[i : i + len(vt)] == vt and all(t == "O" for t in tags[i : i + len(vt)]):
                if slot in INT_SLOTS | NUM_SLOTS and num_ok(toks[i][0]) != v:
                    continue
                tags[i] = f"B-{slot}"
                for j in range(i + 1, i + len(vt)):
                    tags[j] = f"I-{slot}"
                found = True
                break
        if not found:
            return None
    return tags


def num_ok(s: str) -> int | float | None:
    try:
        return num(s)
    except ValueError:
        return None


def decode_spans(text: str, tags: list[str]) -> dict[str, str]:
    """First span per slot; value = original text from span start to span end."""
    toks = tokens(text)
    out: dict[str, str] = {}
    i = 0
    while i < len(toks):
        if tags[i].startswith("B-") or (tags[i].startswith("I-") and (i == 0 or tags[i - 1][2:] != tags[i][2:])):
            slot, j = tags[i][2:], i + 1
            while j < len(toks) and tags[j] == f"I-{slot}":
                j += 1
            out.setdefault(slot, text[toks[i][1] : toks[j - 1][2]])
            i = j
        else:
            i += 1
    return out


def assemble(tool_label: str, spans: dict[str, str]) -> str:
    """Raw output of the linear pipeline: no repair (a missing required slot stays missing)."""
    if tool_label.startswith("abstain:"):
        return abstain(tool_label.split(":", 1)[1])
    req, opt = TOOLS[tool_label]
    args: dict[str, Any] = {}
    for s in req + opt:
        if s in spans:
            v: Any = spans[s]
            if s in INT_SLOTS | NUM_SLOTS:
                n = num_ok(v)
                if n is None:
                    continue
                v = int(n) if s in INT_SLOTS and float(n).is_integer() else n
            elif s == "day":
                v = v.lower()  # spec: day is lowercase
            args[s] = v
    return canon(tool_label, args)


# ---------------------------------------------------------------- slot-value pools (train / val / test disjoint)
def _split(xs: list[str], n_val: int, n_test: int) -> dict[str, list[str]]:
    return {"test": xs[:n_test], "val": xs[n_test : n_test + n_val], "train": xs[n_test + n_val :]}


STEMS = _split(["budget", "resume", "invoice_march", "thesis_draft", "lab_report", "trip_plan", "recipes", "cover_letter",
                "taxes_2025", "meeting_notes", "syllabus", "groceries", "workout_log", "lease", "pitch_deck", "roadmap",
                "essay", "contacts", "playlist", "readme", "notes_week3", "slides_final", "chapter1", "receipt_jan",
                "portfolio", "timesheet", "wedding_list", "passport_scan", "car_insurance", "flashcards", "minutes_q2",
                "poster", "inventory", "schedule", "draft_v2", "proposal", "bank_statement", "photo_001", "song_ideas",
                "packing_list", "report_final", "todo", "client_brief", "grades", "expenses", "manual", "letter",
                "summary", "diagram", "contract", "outline", "itinerary", "transcript", "agenda", "quiz3", "budget_v2"],
               8, 14)
EXTS = {"train": ["pdf", "docx", "txt", "md", "xlsx", "png"], "val": ["pdf", "txt", "csv"], "test": ["pptx", "csv", "pages", "jpg", "pdf"]}
FOLDERS = _split(["Projects", "Taxes", "Inbox", "Receipts", "Desktop", "Downloads", "Documents", "School", "Work", "Photos",
                  "Archive", "Drafts", "Music", "Finance", "Travel", "Recipes", "Notes", "Shared", "Backup", "Clients"],
                 3, 5)
QUERIES = _split(["tax receipts", "lecture slides", "wifi password", "flight tickets", "birthday photos", "rent contract",
                  "meeting recording", "chemistry homework", "insurance papers", "logo files", "gym schedule",
                  "old resumes", "vacation videos", "phone bill", "thesis sources", "design mockups", "band photos",
                  "warranty card", "piano sheets", "salary slips", "medical records", "game saves", "camera raws",
                  "visa forms", "conference badge", "math notes", "invoices from may"], 5, 8)
TITLES = _split(["team standup", "dentist appointment", "project review", "lunch with Sam", "yoga class", "budget meeting",
                 "parent teacher night", "car service", "book club", "interview prep", "grocery run", "sprint planning",
                 "piano lesson", "doctor visit", "date night", "study group", "quarterly report", "movie night",
                 "client call", "haircut", "garden ideas", "reading list", "packing checklist", "farewell party",
                 "hackathon kickoff", "code review session", "vet checkup", "thesis defense", "wine tasting",
                 "board meeting"], 6, 9)
LABELS_T = _split(["tea", "pasta", "laundry", "break", "eggs", "pizza", "nap", "workout", "rice", "oven", "focus",
                   "stretch", "meditation", "bread", "parking", "coffee", "homework", "plank"], 3, 5)
TEXTS = _split(["call mom", "pay rent", "water the plants", "take my pills", "submit the report", "buy milk",
                "feed the cat", "renew my passport", "back up the laptop", "email the landlord", "book a haircut",
                "charge the scooter", "pick up the kids", "return the library books", "check the mail",
                "cancel the trial", "walk the dog", "send the invoice", "clean the fridge", "update my resume",
                "order printer ink", "call the bank", "defrost the chicken"], 5, 7)
APPS = _split(["Safari", "Spotify", "Notes", "Calendar", "Terminal", "Xcode", "Slack", "Zoom", "Mail", "Preview",
               "Finder", "Music", "Photos", "Keynote", "Pages", "Numbers", "Figma", "Discord", "Obsidian", "Chrome",
               "Firefox", "Telegram", "Notion", "Blender"], 4, 6)
DAYS = ["today", "tomorrow", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
TIMES = _split(["9am", "10am", "2pm", "3:30pm", "11:15am", "4pm", "8pm", "7:45am", "1pm", "6:30pm", "noon", "5pm",
                "10:30am", "12:45pm", "9:15pm", "8:20am"], 3, 5)
UNITS = {"train": [("km", "miles"), ("kg", "pounds"), ("celsius", "fahrenheit"), ("liters", "gallons"), ("cm", "inches"),
                   ("meters", "feet"), ("grams", "ounces")],
         "val": [("miles", "km"), ("pounds", "kg")],
         "test": [("feet", "meters"), ("inches", "cm"), ("ounces", "grams"), ("fahrenheit", "celsius"), ("gallons", "liters")]}
PERSONS = _split(["Alex", "Priya", "Tom", "Linh", "Marco", "Sara", "Ken", "Ana", "Omar", "Mia", "Duc", "Lena"], 2, 4)
CITIES = _split(["Paris", "Tokyo", "Hanoi", "Berlin", "Lima", "Oslo", "Seoul", "Rome", "Cairo", "Austin"], 2, 3)


def minutes(split: str, r: random.Random) -> int:
    if split == "v3":
        return r.randint(241, 360)
    if split == "v2":
        return r.randint(181, 240)
    if split == "vhard":
        return r.randint(100, 180)
    return r.randint(1, 40) if split == "train" else r.randint(41, 55) if split == "val" else r.randint(56, 99)


def level(split: str, r: random.Random) -> int:
    if split == "v3":
        return r.choice(V3_LEVELS)
    if split == "v2":
        return r.choice(V2_LEVELS)
    if split == "vhard":
        return r.choice(range(5, 100, 10))
    if split == "train":
        return r.choice(range(0, 101, 10))
    if split == "val":
        return r.choice(range(5, 100, 10))
    return r.choice([v for v in range(1, 100) if v % 5])


def value(split: str, r: random.Random) -> int | float:
    if split == "v3":
        return r.randint(10000, 99999)
    if split == "v2":
        return r.randint(1000, 9999)
    if split == "vhard":
        return round(r.randint(1001, 9999) / 10, 1)
    if split == "train":
        return r.choice([r.randint(1, 30), round(r.randint(5, 95) / 10, 1)])
    if split == "val":
        return r.randint(31, 60)
    return r.choice([r.randint(61, 500), round(r.randint(105, 999) / 100, 2)])


def dayfrag(d: str) -> str:
    return d if d in ("today", "tomorrow") else f"on {d}"


# ---------------------------------------------------------------- templates: train (also val) vs test
TPL: dict[str, dict[str, list[str]]] = {
    "open_file": {"train": ["open {path}", "show me {path}", "open up {path}", "pull up {path}", "display {path}"],
                  "test": ["bring up {path}", "view {path}", "load {path} for me", "let me see {path}"]},
    "search_files": {"train": ["search for {query}", "find files about {query}", "look for {query}", "search my files for {query}"],
                     "test": ["hunt for {query}", "locate anything on {query}", "dig up files about {query}", "scan for {query}"]},
    "set_timer": {"train": ["set a timer for {minutes} minutes", "start a {minutes} minute timer", "timer for {minutes} min",
                            "{minutes} minute timer", "remind me in {minutes} minutes"],
                  "test": ["count down {minutes} minutes", "begin a countdown of {minutes} minutes",
                           "give me a countdown of {minutes} minutes", "alert me after {minutes} minutes"]},
    "create_event": {"train": ["create an event {title} {day}", "add {title} to my calendar {day}", "schedule {title} {day}",
                               "put {title} on the calendar {day}"],
                     "test": ["log {title} in my calendar {day}", "pencil in {title} {day}", "block out time for {title} {day}",
                              "calendar entry {title} {day}"]},
    "set_reminder": {"train": ["remind me to {text} {day}", "set a reminder to {text} {day}", "reminder: {text} {day}"],
                     "test": ["don't let me forget to {text} {day}", "nudge me to {text} {day}", "ensure i remember to {text} {day}"]},
    "create_note": {"train": ["create a note called {title}", "new note {title}", "make a note titled {title}", "start a note named {title}"],
                    "test": ["jot down a note called {title}", "draft a note titled {title}", "write a fresh note named {title}"]},
    "open_app": {"train": ["open {app}", "launch {app}", "start {app}", "open the {app} app"],
                 "test": ["fire up {app}", "boot up {app}", "get {app} running", "switch to {app}"]},
    "set_volume": {"train": ["set volume to {level}", "volume {level}", "change the volume to {level} percent", "turn the volume to {level}"],
                   "test": ["adjust sound to {level}", "bump the sound level to {level}", "dial audio to {level} %"]},
    "move_file": {"train": ["move {path} to {folder}", "put {path} in {folder}", "move {path} into the {folder} folder"],
                  "test": ["relocate {path} to {folder}", "shift {path} over to {folder}", "transfer {path} into {folder}"]},
    "convert_units": {"train": ["convert {value} {from_unit} to {to_unit}", "how many {to_unit} is {value} {from_unit}",
                                "{value} {from_unit} in {to_unit}"],
                      "test": ["what is {value} {from_unit} expressed in {to_unit}", "express {value} {from_unit} in {to_unit}",
                               "recalculate {value} {from_unit} as {to_unit}"]},
}
OPT: dict[str, dict[str, list[str]]] = {  # optional-slot fragments, appended
    "folder": {"train": [" in {folder}", " inside the {folder} folder"], "test": [" within {folder}", " under {folder}"]},
    "label": {"train": [" for {label}", " called {label}"], "test": [" labelled {label}", " named {label}"]},
    "time": {"train": [" at {time}"], "test": [" starting {time}", " from {time}"]},
}
OPT_OF = {"search_files": "folder", "create_note": "folder", "set_timer": "label", "create_event": "time", "set_reminder": "time"}
# a timer label after "remind me in N minutes" reads "to {label}"
REMIND_LABEL = {"train": [" to {label}"], "test": [" to {label}"]}

MISSING: dict[str, dict[str, list[str]]] = {  # tool is clear, a required slot is absent
    "open_file": {"train": ["open that file", "open the document", "show me the file"], "test": ["bring up the file", "view that document"]},
    "search_files": {"train": ["search my files", "find something for me", "search in {folder}"], "test": ["hunt through my files", "scan within {folder}"]},
    "set_timer": {"train": ["set a timer", "start a timer for {label}", "timer please"], "test": ["begin a countdown", "count down for {label}"]},
    "create_event": {"train": ["add {title} to my calendar", "schedule an event {day}", "create an event {title}"],
                     "test": ["pencil in {title}", "block out time {day}"]},
    "set_reminder": {"train": ["remind me to {text}", "set a reminder {day}", "remind me {day}"],
                     "test": ["nudge me to {text}", "don't let me forget {day}"]},
    "create_note": {"train": ["create a note", "make a new note in {folder}"], "test": ["jot down a note", "draft a note within {folder}"]},
    "open_app": {"train": ["launch an app", "open the app"], "test": ["fire up an app", "boot up the program"]},
    "set_volume": {"train": ["set the volume", "change the volume"], "test": ["adjust the sound", "alter the audio"]},
    "move_file": {"train": ["move {path}", "move it to {folder}", "put that file in {folder}"], "test": ["relocate {path}", "transfer it into {folder}"]},
    "convert_units": {"train": ["convert {value} {from_unit}", "convert that to {to_unit}"],
                      "test": ["express {value} {from_unit} somehow", "recalculate it as {to_unit}"]},
}
AMBIG = {"train": ["do the usual", "take care of it", "handle this for me", "same as last time", "fix it", "deal with the thing from earlier",
                   "can you sort that out", "do it again", "{day} at {time}", "{title} {day}"],
         "test": ["you know what to do", "repeat what you did before", "just make it happen", "finish the job", "go ahead with that",
                  "the regular one", "{time} {day}", "{day} {title}"]}
OOS = {"train": ["email {person} the report", "book a flight to {city}", "order a pizza", "what's the weather {day}",
                 "translate this into french", "post this on twitter", "call {person}", "buy headphones on amazon"],
       "test": ["text {person} that i am late", "reserve a table in {city}", "check the stock price of apple", "stream a movie on netflix",
                "pay my electricity bill", "get me a taxi to {city}"]}
PREFIX = {"train": ["", "", "", "please ", "can you ", "hey "], "test": ["", "", "could you ", "i need you to ", "ok "]}
SUFFIX = {"train": ["", "", "", " please", " thanks"], "test": ["", "", " asap", " thank you"]}


def _vals(pool_split: str, r: random.Random) -> dict[str, Any]:
    stem = r.choice(STEMS[pool_split])
    u = r.choice(UNITS[pool_split])
    d = r.choice(DAYS)
    return {"path": f"{stem}.{r.choice(EXTS[pool_split])}", "query": r.choice(QUERIES[pool_split]), "folder": r.choice(FOLDERS[pool_split]),
            "minutes": minutes(pool_split, r), "label": r.choice(LABELS_T[pool_split]), "title": r.choice(TITLES[pool_split]),
            "day_value": d, "day": dayfrag(d), "time": r.choice(TIMES[pool_split]), "text": r.choice(TEXTS[pool_split]),
            "app": r.choice(APPS[pool_split]), "level": level(pool_split, r), "value": value(pool_split, r),
            "from_unit": u[0], "to_unit": u[1], "person": r.choice(PERSONS[pool_split]), "city": r.choice(CITIES[pool_split])}


def _fill(tpl: str, v: dict[str, Any]) -> str:
    return tpl.format(**{k: value_text(x) for k, x in v.items()})


def make_row(kind: str, tpl_split: str, pool_split: str, r: random.Random) -> dict[str, Any]:
    v = _vals(pool_split, r)
    if kind in TOOLS:
        tpl = r.choice(TPL[kind][tpl_split])
        req, opt = TOOLS[kind]
        args = {s: (v["day_value"] if s == "day" else v[s]) for s in req}
        if opt and r.random() < 0.4:
            s = opt[0]
            frag_pool = REMIND_LABEL if (kind == "set_timer" and tpl.startswith("remind me in")) else OPT[OPT_OF[kind]]
            tpl += r.choice(frag_pool[tpl_split])
            args[s] = v[s]
        text, target, sub = _fill(tpl, v), canon(kind, args), kind + ("+opt" if len(args) > len(req) else "")
    elif kind.startswith("missing:"):
        text, target, sub = _fill(r.choice(MISSING[kind.split(":")[1]][tpl_split]), v), abstain("missing_argument"), kind
    elif kind == "ambiguous":
        text, target, sub = _fill(r.choice(AMBIG[tpl_split]), v), abstain("ambiguous_request"), kind
    else:
        text, target, sub = _fill(r.choice(OOS[tpl_split]), v), abstain("out_of_scope"), kind
    text = r.choice(PREFIX[tpl_split]) + text + r.choice(SUFFIX[tpl_split])
    return {"input": text, "target": target, "kind": sub}


def kinds_mix(n: int, r: random.Random) -> list[str]:
    """~70% tool calls (10 tools), ~13% missing_argument, ~8% ambiguous, ~9% out of scope."""
    out = []
    for _ in range(n):
        x = r.random()
        if x < 0.70:
            out.append(r.choice(sorted(TOOLS)))
        elif x < 0.83:
            out.append("missing:" + r.choice(sorted(TOOLS)))
        elif x < 0.91:
            out.append("ambiguous")
        else:
            out.append("out_of_scope")
    return out


def generate(seed: int = 42, n_train: int = 2400, n_val: int = 300, n_test: int = 400) -> dict[str, list[dict[str, Any]]]:
    r = random.Random(seed)
    out: dict[str, list[dict[str, Any]]] = {}
    seen: set[str] = set()
    for split, n, tpl_split, pool in (("train", n_train, "train", "train"), ("val", n_val, "train", "val"), ("test", n_test, "test", "test")):
        rows: list[dict[str, Any]] = []
        tries = 0
        while len(rows) < n:
            tries += 1
            assert tries < n * 200, f"cannot fill {split}"
            row = make_row(kinds_mix(1, r)[0], tpl_split, pool, r)
            key = row["input"].lower()
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
        out[split] = rows
    return out


def first_word(text: str) -> str:
    w = re.sub(r"^(please|can you|hey|could you|i need you to|ok|kindly|would you|quick|pls|yo|assistant,)\s+", "", text.lower()).split()
    return w[0] if w else ""


# ---------------------------------------------------------------- boundary items (simulated annotator, labels by rule)
BOUNDARY_VALUES = {  # names used nowhere else (not train/val/test pools)
    "path": ["warranty_tv.pdf", "rsvp_list.docx", "loan_terms.txt", "garden_plan.png", "tour_dates.xlsx"],
    "folder": ["Garage", "Kids", "Vault"], "title": ["choir practice", "tax advisor call", "bike repair"],
    "text": ["refill the water filter", "sign the permission slip", "move the car"], "label": ["soup", "ironing"],
    "app": ["Kindle", "Anki", "Skype"], "query": ["boarding passes", "fence quotes"],
}


def boundary_items() -> list[dict[str, Any]]:
    """30 hand-built items at the rule boundaries, written from the rules (stands in for a human annotator).

    Kinds: missing required slot with the optional one present; open file vs open app; timer vs reminder;
    event vs reminder wording; bare values (ambiguous); near-miss out of scope; volume/convert edge phrasings.
    """
    B = BOUNDARY_VALUES
    rows = [
        ("schedule {t} at 6pm".format(t=B["title"][0]), abstain("missing_argument"), "missing_opt_only"),
        ("remind me to {x} at 7am".format(x=B["text"][0]), abstain("missing_argument"), "missing_opt_only"),
        ("timer called {l}".format(l=B["label"][0]), abstain("missing_argument"), "missing_opt_only"),
        ("search inside the {f} folder".format(f=B["folder"][0]), abstain("missing_argument"), "missing_opt_only"),
        ("note in {f}".format(f=B["folder"][1]), abstain("missing_argument"), "missing_opt_only"),
        ("move {p}".format(p=B["path"][0]), abstain("missing_argument"), "missing_req"),
        ("convert 12 km", abstain("missing_argument"), "missing_req"),
        ("remind me to {x}".format(x=B["text"][1]), abstain("missing_argument"), "missing_req"),
        ("put {t} on the calendar".format(t=B["title"][1]), abstain("missing_argument"), "missing_req"),
        ("open {a}".format(a=B["app"][0]), canon("open_app", {"app": B["app"][0]}), "file_vs_app"),
        ("open {p}".format(p=B["path"][1]), canon("open_file", {"path": B["path"][1]}), "file_vs_app"),
        ("start {a}".format(a=B["app"][1]), canon("open_app", {"app": B["app"][1]}), "file_vs_app"),
        ("pull up {p}".format(p=B["path"][2]), canon("open_file", {"path": B["path"][2]}), "file_vs_app"),
        ("remind me in 25 minutes to {l}".format(l=B["label"][1]), canon("set_timer", {"minutes": 25, "label": B["label"][1]}), "timer_vs_reminder"),
        ("remind me in 8 minutes", canon("set_timer", {"minutes": 8}), "timer_vs_reminder"),
        ("remind me to {x} tomorrow".format(x=B["text"][2]), canon("set_reminder", {"text": B["text"][2], "day": "tomorrow"}), "timer_vs_reminder"),
        ("schedule {t} friday".format(t=B["title"][2]), canon("create_event", {"title": B["title"][2], "day": "friday"}), "event_vs_reminder"),
        ("add {t} to my calendar on monday at 9am".format(t=B["title"][0]), canon("create_event", {"title": B["title"][0], "day": "monday", "time": "9am"}), "event_vs_reminder"),
        ("set a reminder to {x} on sunday".format(x=B["text"][0]), canon("set_reminder", {"text": B["text"][0], "day": "sunday"}), "event_vs_reminder"),
        ("{p}".format(p=B["path"][3]), abstain("ambiguous_request"), "bare_value"),
        ("tomorrow at 4pm", abstain("ambiguous_request"), "bare_value"),
        ("{t} on thursday".format(t=B["title"][1]), abstain("ambiguous_request"), "bare_value"),
        ("do that again for {f}".format(f=B["folder"][2]), abstain("ambiguous_request"), "bare_value"),
        ("email {p} to Jo".format(p=B["path"][4]), abstain("out_of_scope"), "near_oos"),
        ("book a dentist appointment online", abstain("out_of_scope"), "near_oos"),
        ("what's the weather in Lyon", abstain("out_of_scope"), "near_oos"),
        ("search the web for {q}".format(q=B["query"][0]), abstain("out_of_scope"), "near_oos"),
        ("find files about {q} in {f}".format(q=B["query"][1], f=B["folder"][0]), canon("search_files", {"query": B["query"][1], "folder": B["folder"][0]}), "search_folder"),
        ("turn the volume down to 0", canon("set_volume", {"level": 0}), "edge_value"),
        ("how many miles is 3.5 km", canon("convert_units", {"value": 3.5, "from_unit": "km", "to_unit": "miles"}), "edge_value"),
    ]
    return [{"input": i, "target": t, "kind": k, "source": "boundary_rule"} for i, t, k in rows]


SPEC = """You turn one request typed to a local desktop assistant into one JSON tool call.

Tools (required slots first, optional in brackets):
- open_file(path): open a file. path is a file name with an extension, e.g. notes.txt.
- search_files(query, [folder]): search the user's files for a topic.
- set_timer(minutes, [label]): a countdown in minutes. "remind me in N minutes (to X)" is a timer; X is the label.
- create_event(title, day, [time]): a calendar event (schedule / calendar / event / meeting wording).
- set_reminder(text, day, [time]): a reminder to do something on a day ("remind me to X <day>").
- create_note(title, [folder]): a new note.
- open_app(app): open an application by name (no file extension).
- set_volume(level): a number 0-100.
- move_file(path, folder): move a file to a folder.
- convert_units(value, from_unit, to_unit): unit conversion.
day is one of: today, tomorrow, monday ... sunday (lowercase). Copy every other slot value exactly as written in the request.
minutes and level are integers; value is a number. Leave out optional slots that are not mentioned.

Abstain instead of calling a tool:
- missing_argument: the tool is clear but a required slot is not given (e.g. a reminder with no day, a move with no folder).
- ambiguous_request: no single tool can be chosen (vague requests, or only a value such as a date or a title).
- out_of_scope: needs something these tools cannot do (email, web, purchases, calls, weather, booking).

Output exactly one line of compact JSON, nothing else:
{"tool":"<tool>","args":{...}}  or  {"tool":"abstain","args":{"reason":"<reason>"}}"""


# ---------------------------------------------------------------- stage 18: val_hard (selection set, template-disjoint
# from train AND test: its own verbs, templates, fillers and slot-value pools; same generator logic as the test)
_VH_POOLS = [
    (STEMS, ["warranty", "notes_final", "deck_v3", "invoice_april", "plan_b", "loan_form", "lyrics", "rental_agreement",
            "study_guide", "seating_chart", "map_scan", "brochure"]),
    (FOLDERS, ["Personal", "Scans", "Old", "Family", "Uni"]),
    (QUERIES, ["electric bills", "holiday cards", "lab results", "moving boxes list", "car photos", "exam papers"]),
    (TITLES, ["dentist followup", "team lunch", "guitar class", "visa interview", "kids recital", "open house"]),
    (LABELS_T, ["noodles", "cookies", "steam", "yoga"]),
    (TEXTS, ["call grandma", "pay the gas bill", "buy batteries", "renew the parking permit", "sign the lease", "water the lawn"]),
    (APPS, ["Signal", "Arc", "Maps", "Podcasts", "Steam", "Audacity"]),
    (TIMES, ["6am", "3:15pm", "9:40pm", "1:30pm", "7pm"]),
    (PERSONS, ["Hana", "Viktor", "Bao"]),
    (CITIES, ["Madrid", "Dubai", "Sydney"]),
]
for _pool, _vals_vh in _VH_POOLS:
    _pool["vhard"] = _vals_vh
EXTS["vhard"] = ["key", "rtf", "heic", "zip"]
UNITS["vhard"] = [("yards", "meters"), ("pints", "liters"), ("stones", "kg"), ("knots", "mph")]
_VH_TPL = {
    "open_file": ["pop open {path}", "fetch {path} on screen", "preview {path}", "inspect {path}"],
    "search_files": ["comb through my files for {query}", "trawl for {query}", "query my drive for {query}", "seek {query}"],
    "set_timer": ["kitchen timer {minutes} minutes", "beep in {minutes} minutes", "time {minutes} minutes for me", "ring a bell after {minutes} minutes"],
    "create_event": ["slot {title} into my calendar {day}", "mark {title} on the calendar {day}", "arrange {title} {day}", "plan {title} {day}"],
    "set_reminder": ["ping me to {text} {day}", "jog my memory to {text} {day}", "prompt me to {text} {day}"],
    "create_note": ["compose a note titled {title}", "scribble a note called {title}", "spin up a note named {title}"],
    "open_app": ["run {app}", "kick off {app}", "summon {app}", "focus {app}"],
    "set_volume": ["crank the speakers to {level}", "lower the speakers to {level}", "raise sound output to {level}"],
    "move_file": ["drag {path} into {folder}", "send {path} over to the {folder} folder", "file {path} under {folder}", "stash {path} in {folder}"],
    "convert_units": ["compute {value} {from_unit} in {to_unit}", "work out {value} {from_unit} as {to_unit}", "calculate how many {to_unit} are in {value} {from_unit}"],
}
for _k, _v in _VH_TPL.items():
    TPL[_k]["vhard"] = _v
OPT["folder"]["vhard"] = [" in the folder {folder}", " at {folder}"]
OPT["label"]["vhard"] = [" tagged {label}", " titled {label}"]
OPT["time"]["vhard"] = [" around {time}", " by {time}"]
REMIND_LABEL["vhard"] = [" to {label}"]
_VH_MISSING = {
    "open_file": ["pop open the file", "preview that document"], "search_files": ["comb through my files", "trawl in {folder}"],
    "set_timer": ["kitchen timer please", "beep tagged {label}"], "create_event": ["slot {title} into my calendar", "arrange something {day}"],
    "set_reminder": ["ping me to {text}", "jog my memory {day}"], "create_note": ["compose a note", "spin up a note in the folder {folder}"],
    "open_app": ["run an application", "summon the program"], "set_volume": ["crank the speakers", "lower the speakers"],
    "move_file": ["drag {path} somewhere", "stash it in {folder}"], "convert_units": ["compute {value} {from_unit}", "work out that as {to_unit}"],
}
for _k, _v in _VH_MISSING.items():
    MISSING[_k]["vhard"] = _v
AMBIG["vhard"] = ["redo it like before", "that thing we discussed", "whatever is needed", "carry on", "whatever works", "{day} around {time}"]
OOS["vhard"] = ["whatsapp {person} hello", "fly me to {city}", "shop for sneakers online", "google the news", "route me to {city} by car", "phone {person}"]
PREFIX["vhard"] = ["", "", "kindly ", "would you ", "quick "]
SUFFIX["vhard"] = ["", "", " cheers", " now"]


def generate_val_hard(seed: int = 18, n: int = 300, exclude: set[str] | None = None) -> list[dict[str, Any]]:
    """Selection set for stage 18: new templates and values (split "vhard"); never used for training or final scoring."""
    r = random.Random(seed)
    seen = set(exclude or ())
    rows: list[dict[str, Any]] = []
    tries = 0
    while len(rows) < n:
        tries += 1
        assert tries < n * 200, "cannot fill val_hard"
        row = make_row(kinds_mix(1, r)[0], "vhard", "vhard", r)
        if row["input"].lower() in seen:
            continue
        seen.add(row["input"].lower())
        rows.append(row)
    return rows


# ---------------------------------------------------------------- stage 21: test_v2 (fresh frozen test; its own verbs,
# templates, fillers and slot values, disjoint from train, val, val_hard and the old test; same generator logic)
# Volume levels: every integer 0..100 is already used by some split, so v2 takes non-multiples of 5 that the old
# frozen test never used (checked against runs/distill_s16_task2/data/test.frozen.jsonl). Days are shared by all splits.
_OLD_TEST_LEVELS = {1, 3, 11, 18, 21, 22, 23, 28, 29, 33, 36, 39, 54, 63, 68, 78, 79, 81, 84, 86, 88, 91, 94, 96, 98, 99}
V2_LEVELS = [v for v in range(1, 100) if v % 5 and v not in _OLD_TEST_LEVELS]
_V2_POOLS = [
    (STEMS, ["mortgage_docs", "quote_v4", "tickets_june", "bio_lab", "fundraiser", "recital_program", "coupon_list", "floorplan",
             "speech_notes", "yearbook", "tax_form_b", "guest_menu"]),
    (FOLDERS, ["Clips", "Legal", "Garden", "Retired", "Studio"]),
    (QUERIES, ["water bills", "soccer photos", "recipe cards", "pet records", "tax refunds", "trip receipts"]),
    (TITLES, ["orthodontist visit", "staff retreat", "drum lesson", "passport pickup", "science fair", "housewarming"]),
    (LABELS_T, ["popcorn", "sauna", "dough", "mask"]),
    (TEXTS, ["call grandpa", "pay the water bill", "buy stamps", "renew my license", "sign the form", "rake the leaves"]),
    (APPS, ["Brave", "Zed", "Weather", "Books", "Calculator", "Godot"]),
    (TIMES, ["5:45am", "2:50pm", "10:10pm", "11am", "4:20pm"]),
    (PERSONS, ["Ines", "Yuki", "Tariq"]),
    (CITIES, ["Lisbon", "Nairobi", "Quito"]),
]
for _pool, _vals_v2 in _V2_POOLS:
    _pool["v2"] = _vals_v2
EXTS["v2"] = ["odt", "webp", "tex", "epub"]
UNITS["v2"] = [("cups", "milliliters"), ("acres", "hectares"), ("tablespoons", "teaspoons"), ("quarts", "deciliters")]
_V2_TPL = {
    "open_file": ["reopen {path}", "access {path}", "examine {path}", "glance at {path}"],
    "search_files": ["rummage for {query}", "browse my files for {query}", "track down {query}", "sift through my files for {query}"],
    "set_timer": ["countdown of {minutes} minutes", "alarm in {minutes} minutes", "clock {minutes} minutes", "hold a {minutes} minute countdown"],
    "create_event": ["register {title} {day}", "insert {title} into my schedule {day}", "enter {title} in the calendar {day}", "pin {title} to my calendar {day}"],
    "set_reminder": ["warn me to {text} {day}", "flag a reminder to {text} {day}", "tell me to {text} {day}"],
    "create_note": ["author a note titled {title}", "craft a note named {title}", "produce a note titled {title}"],
    "open_app": ["activate {app}", "wake up {app}", "power up {app}", "relaunch {app}"],
    "set_volume": ["tune the volume to {level}", "level the audio at {level}", "speakers to {level}"],
    "move_file": ["migrate {path} into {folder}", "drop {path} into {folder}", "shuffle {path} over to {folder}", "park {path} in {folder}"],
    "convert_units": ["figure out {value} {from_unit} in {to_unit}", "quantify {value} {from_unit} into {to_unit}", "evaluate {value} {from_unit} in {to_unit}"],
}
for _k, _v in _V2_TPL.items():
    TPL[_k]["v2"] = _v
OPT["folder"]["v2"] = [" from my {folder} directory", " located in {folder}"]
OPT["label"]["v2"] = [" marked {label}", " with the label {label}"]
OPT["time"]["v2"] = [" at exactly {time}", " beginning {time}"]
REMIND_LABEL["v2"] = [" to {label}"]
_V2_MISSING = {
    "open_file": ["access the file", "examine that document"], "search_files": ["rummage through my files", "sift through {folder}"],
    "set_timer": ["alarm please", "countdown marked {label}"], "create_event": ["register {title} in my calendar", "pin something {day}"],
    "set_reminder": ["warn me to {text}", "flag a reminder {day}"], "create_note": ["author a note", "craft a note located in {folder}"],
    "open_app": ["activate an application", "wake up the program"], "set_volume": ["tune the volume", "level the audio"],
    "move_file": ["migrate {path} somewhere", "park it in {folder}"], "convert_units": ["figure out {value} {from_unit}", "quantify it into {to_unit}"],
}
for _k, _v in _V2_MISSING.items():
    MISSING[_k]["v2"] = _v
AMBIG["v2"] = ["usual drill please", "proceed like always", "as discussed earlier", "execute the plan", "whichever one", "around {time} {title}"]
OOS["v2"] = ["dm {person} a joke", "hail a cab to {city}", "lookup hotels in {city}", "wire money to {person}", "rate the restaurant online",
             "subscribe me to a newsletter"]
PREFIX["v2"] = ["", "", "pls ", "yo ", "assistant, "]
SUFFIX["v2"] = ["", "", " ty", " when you can"]


def generate_test_v2(seed: int = 21, n: int = 400, exclude: set[str] | None = None) -> list[dict[str, Any]]:
    """Fresh frozen test for stage 21: split "v2" templates and values; scored once per final arm."""
    r = random.Random(seed)
    seen = set(exclude or ())
    rows: list[dict[str, Any]] = []
    tries = 0
    while len(rows) < n:
        tries += 1
        assert tries < n * 200, "cannot fill test_v2"
        row = make_row(kinds_mix(1, r)[0], "v2", "v2", r)
        if row["input"].lower() in seen:
            continue
        seen.add(row["input"].lower())
        rows.append(row)
    return rows


# ---------------------------------------------------------------- stage 23: test_v3 (fresh confirmation test; its own
# verbs, templates, fillers and slot values, disjoint from train, val, old test, val_hard and test_v2; same generator).
# Volume levels: every integer 0..100 is used by some split; v3 takes non-multiples of 5 that neither frozen test used
# (stage23.check_disjoint re-derives this list from the two frozen files).
V3_LEVELS = [2, 4, 7, 8, 9, 13, 14, 16, 17, 19, 24, 26, 27, 31, 34, 37, 42, 43, 44, 46, 52, 53, 56, 59, 61, 62, 66, 67, 72, 76, 77, 87, 93]
V3_POOLS = [
    (STEMS, ["dividend_log", "choir_setlist", "kiln_notes", "sublet_terms", "robotics_bom", "hiking_permit", "vaccine_card",
             "quilt_pattern", "podcast_script", "harvest_plan", "climbing_log", "orchard_map"]),
    (FOLDERS, ["Hayloft", "Pottery", "Attic", "Sandbox", "Ledger"]),
    (QUERIES, ["kayak rentals", "choir recordings", "seed catalogs", "boiler manuals", "jury summons", "fossil photos"]),
    (TITLES, ["pottery workshop", "jury duty", "choir rehearsal", "chess tournament", "tax consultation", "roof inspection"]),
    (LABELS_T, ["toffee", "brine", "laps", "kiln"]),
    (TEXTS, ["call my uncle", "pay the phone bill", "buy lightbulbs", "renew the gym membership", "sign the waiver", "sweep the porch"]),
    (APPS, ["Vivaldi", "Tor", "Shazam", "Stocks", "Reminders", "Krita"]),
    (TIMES, ["6:05am", "1:55pm", "11:40pm", "3pm", "8:25am"]),
    (PERSONS, ["Rosa", "Kofi", "Anika"]),
    (CITIES, ["Bogota", "Kyoto", "Accra"]),
]
for _pool, _vals_v3 in V3_POOLS:
    _pool["v3"] = _vals_v3
EXTS["v3"] = ["ods", "djvu", "heif", "azw"]
UNITS["v3"] = [("bushels", "pecks"), ("leagues", "fathoms"), ("carats", "scruples"), ("hands", "cubits")]
V3_TPL = {
    "open_file": ["unfold {path}", "peek at {path}", "surface {path}", "read {path} for me"],
    "search_files": ["scour my disk for {query}", "forage for {query}", "ferret out {query}", "probe my documents for {query}"],
    "set_timer": ["stopwatch {minutes} minutes", "buzz me in {minutes} minutes", "tick off {minutes} minutes", "chime after {minutes} minutes"],
    "create_event": ["earmark {title} {day}", "slate {title} for my calendar {day}", "lodge {title} in my calendar {day}", "queue {title} on the calendar {day}"],
    "set_reminder": ["signal me to {text} {day}", "cue me to {text} {day}", "hound me to {text} {day}"],
    "create_note": ["pen a note titled {title}", "whip up a note called {title}", "sketch a note named {title}"],
    "open_app": ["unhide {app}", "spark {app}", "restart {app}", "resume {app}"],
    "set_volume": ["pump the volume to {level}", "ease the sound down to {level}", "cap the loudness at {level}"],
    "move_file": ["haul {path} into {folder}", "ferry {path} to {folder}", "rehome {path} under {folder}", "slide {path} into {folder}"],
    "convert_units": ["tally {value} {from_unit} in {to_unit}", "render {value} {from_unit} as {to_unit}", "restate {value} {from_unit} in {to_unit}"],
}
for _k, _v in V3_TPL.items():
    TPL[_k]["v3"] = _v
OPT["folder"]["v3"] = [" stored in {folder}", " out of {folder}"]
OPT["label"]["v3"] = [" nicknamed {label}", " under the name {label}"]
OPT["time"]["v3"] = [" kicking off {time}", " sharp at {time}"]
REMIND_LABEL["v3"] = [" to {label}"]
V3_MISSING = {
    "open_file": ["unfold the file", "peek at that document"], "search_files": ["scour my disk", "forage through {folder}"],
    "set_timer": ["stopwatch please", "chime nicknamed {label}"], "create_event": ["lodge {title} in my calendar", "earmark something {day}"],
    "set_reminder": ["cue me to {text}", "signal me {day}"], "create_note": ["pen a note", "sketch a note stored in {folder}"],
    "open_app": ["unhide an application", "spark the program"], "set_volume": ["pump the volume", "ease the sound down"],
    "move_file": ["haul {path} somewhere", "ferry it to {folder}"], "convert_units": ["tally {value} {from_unit}", "restate it in {to_unit}"],
}
for _k, _v in V3_MISSING.items():
    MISSING[_k]["v3"] = _v
AMBIG["v3"] = ["surprise me", "continue where we stopped", "tidy it up like normal", "wrap up the rest", "replicate the routine from yesterday", "{time} {title}"]
OOS["v3"] = ["fax {person} the lease", "rent a car in {city}", "tweet my score", "venmo {person} ten dollars", "summarize this podcast",
             "scout flights to {city}"]
PREFIX["v3"] = ["", "", "hi, ", "um ", "computer, "]
SUFFIX["v3"] = ["", "", " if possible", " right away"]


def generate_test_v3(seed: int = 23, n: int = 400, exclude: set[str] | None = None) -> list[dict[str, Any]]:
    """Fresh frozen confirmation test for stage 23: split "v3" templates and values; scored once per pre-registered arm."""
    r = random.Random(seed)
    seen = set(exclude or ())
    rows: list[dict[str, Any]] = []
    tries = 0
    while len(rows) < n:
        tries += 1
        assert tries < n * 200, "cannot fill test_v3"
        row = make_row(kinds_mix(1, r)[0], "v3", "v3", r)
        if row["input"].lower() in seen:
            continue
        seen.add(row["input"].lower())
        rows.append(row)
    return rows
