"""Teacher labeler: a local LM picks one spec label per request (spec + train few-shot as a cached prefix).

  python -m tool_lm.distill.label --in tool_lm/data/splits_v2/val.jsonl --out runs/X/teacher_val_labels.jsonl

If input rows carry a gold `target`, accuracy against it is printed and saved (use val only, never test).
Prefix KV cache: the spec and examples are prefilled once and copied for every request.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tool_lm.distill.spec import LABELS, label_to_target, spec_text, target_to_label

_LOWER = {l.lower(): l for l in LABELS}


def parse_label(text: str) -> str | None:
    line = text.strip().splitlines()[0].strip().strip("`'\".") if text.strip() else ""
    key = line.lower().replace(" ", "")
    if key.startswith("/") and key[1:] in _LOWER and not key[1:].startswith("/"):
        key = key[1:]  # "/route_cheap" -> "route_cheap"
    if key in _LOWER:
        return _LOWER[key]
    for k, v in _LOWER.items():  # tolerate trailing words: "/status (show status)"
        if key.startswith(k) and (len(key) == len(k) or not key[len(k)].isalnum() and key[len(k)] not in "_:"):
            return v
    return None


BOUNDARY = ("route_cheap", "route_routine", "route_complex", "abstain:missing_argument", "abstain:ambiguous_request")


def fewshot(train_path: Path, per_label: int, seed: int, boundary_k: int = 0) -> str:
    rows = [json.loads(l) for l in train_path.open() if l.strip()]
    by: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        if not r["input"].startswith("/"):
            by[target_to_label(r["target"])].append(r["input"])
    rng = random.Random(seed)
    lines = ["", "Examples:"]
    for lab in LABELS:
        k = max(per_label, boundary_k) if lab in BOUNDARY else per_label
        for x in rng.sample(by[lab], min(k, len(by[lab]))):
            lines.append(f"{x}  -> {lab}")
    return "\n".join(lines)


class Labeler:
    def __init__(self, teacher: str, train_path: Path, per_label: int = 2, seed: int = 42,
                 spec: str | None = None, boundary_k: int = 0) -> None:
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.models.cache import make_prompt_cache

        self.mx = mx
        self.model, self.tok = load(teacher)
        self.system = (spec or spec_text()) + "\n" + fewshot(train_path, per_label, seed, boundary_k)
        a, b = self._encode("aaaa"), self._encode("bbbb")
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        self.prefix = a[:n]
        self.cache = make_prompt_cache(self.model)
        self.model(mx.array(self.prefix)[None], cache=self.cache)
        mx.eval([c.state for c in self.cache])
        self.prompt_tokens = 0
        self.gen_tokens = 0

    def _encode(self, request: str) -> list[int]:
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": f"Request: {request}\nLabel:"}]
        text = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        return self.tok.encode(text, add_special_tokens=False)

    def label(self, requests: list[str], max_tokens: int = 16) -> list[tuple[str | None, str]]:
        from mlx_lm import batch_generate

        suffixes = []
        for r in requests:
            ids = self._encode(r)
            assert ids[: len(self.prefix)] == self.prefix
            suffixes.append(ids[len(self.prefix) :])
        caches = [copy.deepcopy(self.cache) for _ in requests]
        resp = batch_generate(self.model, self.tok, suffixes, prompt_caches=caches, max_tokens=max_tokens)
        self.prompt_tokens += sum(map(len, suffixes))
        out = []
        for text in resp.texts:
            self.gen_tokens += len(self.tok.encode(text, add_special_tokens=False))
            out.append((parse_label(text), text))
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", default="tool_lm/data/splits_v2/train.jsonl")
    ap.add_argument("--teacher", default="mlx-community/Qwen3-8B-4bit")
    ap.add_argument("--per-label", type=int, default=2)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--spec-file", default=None, help="spec text to use instead of spec.py's current spec_text()")
    ap.add_argument("--boundary-k", type=int, default=0, help="train examples per boundary label (cheap/routine/complex/missing/ambiguous)")
    args = ap.parse_args()

    rows: list[dict[str, Any]] = [json.loads(l) for l in Path(args.inp).open() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    spec = Path(args.spec_file).read_text().rstrip("\n") if args.spec_file else None
    lab = Labeler(args.teacher, Path(args.train), args.per_label, spec=spec, boundary_k=args.boundary_k)
    print(f"prefix tokens: {len(lab.prefix)}", flush=True)
    t0 = time.time()
    out_rows = []
    for i in range(0, len(rows), args.batch):
        chunk = rows[i : i + args.batch]
        for r, (lbl, raw) in zip(chunk, lab.label([r["input"] for r in chunk])):
            o = {"input": r["input"], "teacher_label": lbl, "teacher_raw": raw}
            if lbl is not None:
                o["teacher_target"] = label_to_target(lbl)
            if "target" in r:
                o["gold_label"] = target_to_label(r["target"])
            for k in ("intended_label", "source"):
                if k in r:
                    o[k] = r[k]
            out_rows.append(o)
        print(f"[{len(out_rows)}/{len(rows)}] {time.time() - t0:.0f}s", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.out).open("w") as f:
        for o in out_rows:
            f.write(json.dumps(o, ensure_ascii=True) + "\n")
    stats: dict[str, Any] = {"n": len(out_rows), "unparsed": sum(o["teacher_label"] is None for o in out_rows),
                             "seconds": round(time.time() - t0, 1), "prefix_tokens": len(lab.prefix),
                             "suffix_prompt_tokens": lab.prompt_tokens, "gen_tokens": lab.gen_tokens, "teacher": args.teacher,
                             "spec_file": args.spec_file, "boundary_k": args.boundary_k, "per_label": args.per_label}
    gold = [o for o in out_rows if "gold_label" in o]
    if gold:
        stats["accuracy_pct"] = round(100 * sum(o["teacher_label"] == o["gold_label"] for o in gold) / len(gold), 2)
        conf = Counter((o["gold_label"], o["teacher_label"]) for o in gold if o["teacher_label"] != o["gold_label"])
        stats["top_confusions"] = [f"{g} -> {p}: {n}" for (g, p), n in conf.most_common(15)]
        grp = lambda l: "command" if l and l.startswith("/") else (l or "none").split(":")[0].split("_")[0]
        stats["group_accuracy_pct"] = round(100 * sum(grp(o["teacher_label"]) == grp(o["gold_label"]) for o in gold) / len(gold), 2)
    Path(args.out).with_suffix(".stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
