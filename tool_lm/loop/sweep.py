"""Run the loop v0 experiment grid (main comparison + seed-size ablation), N processes at a time.

    python -m tool_lm.loop.sweep --out-root runs/loop_v0 --workers 2 --threads 2
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def grid(seeds: list[int]) -> list[tuple[str, dict[str, object]]]:
    runs: list[tuple[str, dict[str, object]]] = []
    for mode in ("loop", "teacher_only", "oracle", "static"):
        for s in seeds:
            runs.append((f"main/{mode}_seed300_s{s}", {"mode": mode, "seed": s, "seed_size": 300}))
    for size in (0, 100, 1000):
        runs.append((f"ablation/loop_seed{size}_s0", {"mode": "loop", "seed": 0, "seed_size": size}))
    # reference: train once on the whole template train split (2400 rows), no loop
    runs.append(("ablation/static_full2400_s0", {"mode": "static", "seed": 0, "seed_size": 2400}))
    return runs


def _done(out_dir: Path, rounds: int) -> bool:
    f = out_dir / "rounds.jsonl"
    return f.exists() and len([ln for ln in f.read_text().splitlines() if ln.strip()]) == rounds + 1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seeds", type=str, default="0,1,2")
    p.add_argument("--rounds", type=int, default=8)
    args = p.parse_args()
    root = Path(args.out_root)
    todo = [(n, o) for n, o in grid([int(s) for s in args.seeds.split(",")]) if not _done(root / n, args.rounds)]
    running: list[tuple[str, subprocess.Popen[bytes], float]] = []
    while todo or running:
        while todo and len(running) < args.workers:
            name, over = todo.pop(0)
            out = root / name
            out.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, "-m", "tool_lm.loop.run", "--out-dir", str(out), "--threads", str(args.threads),
                   "--rounds", str(args.rounds)]
            for k, v in over.items():
                cmd += [f"--{k.replace('_', '-')}", str(v)]
            log = (out / "stdout.log").open("wb")
            running.append((name, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), time.time()))
            print(json.dumps({"start": name}), flush=True)
        for item in list(running):
            name, proc, t0 = item
            if proc.poll() is not None:
                running.remove(item)
                print(json.dumps({"done": name, "rc": proc.returncode, "s": round(time.time() - t0)}), flush=True)
        time.sleep(2)


if __name__ == "__main__":
    main()
