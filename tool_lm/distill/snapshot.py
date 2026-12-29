"""Copy the evidence of every finished distill stage from git-ignored runs/ into a committable results/ snapshot.

  python -m tool_lm.distill.snapshot            # rebuild results/ from runs/ (runs/ is only read, never changed)
  python -m tool_lm.distill.snapshot --check    # verify results/ against results/MANIFEST.json (sha256 of every file)

Kept: RESULTS.md, reports, manifests, pre-registrations, per-arm result.json, frozen tests, teacher labels, predictions.
Left out (listed with sha256 in MANIFEST.json so a local copy can still be checked):
  - checkpoints (*.pt, *.safetensors): too big for git; `python -m tool_lm.distill.reproduce` rebuilds them on a CPU;
  - raw downloads (MASSIVE, CLINC150 archives): fetch them from their source;
  - logs, progress files, run markers;
  - per-item files of stages 12-13: they hold the owner's real RAT prompts (private); only aggregates are kept;
  - exact duplicates of a file already kept (MANIFEST.json says which).
A stage is exported once it has a RESULTS.md or report.json (stages still running are skipped).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

RUNS, RESULTS = Path("runs"), Path("results")
KEEP_EXT = {".md", ".json", ".jsonl", ".txt", ".sha256", ".csv", ".sh", ".py"}
PRIVATE = {"distill_s12_real", "distill_s13_realtrain"}  # per-item files contain real RAT prompts
MAX_BYTES = 10 * 1024 * 1024
LICENSES = {
    "distill_s24_massive": "MASSIVE 1.1 en-US (FitzGerald et al. 2022), CC BY 4.0, https://github.com/alexa/massive",
    "distill_s25_realtext": "MASSIVE 1.1 en-US (FitzGerald et al. 2022), CC BY 4.0, https://github.com/alexa/massive",
    "distill_s26_pretrained": "CLINC150 (Larson et al. 2019), CC BY 3.0, https://github.com/clinc/oos-eval",
}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stages(runs: Path = RUNS) -> list[Path]:
    return sorted(d for d in runs.glob("distill_*") if d.is_dir() and ((d / "RESULTS.md").exists() or (d / "report.json").exists()))


def reason_out(stage: str, rel: Path) -> str | None:
    """Why a file under runs/<stage>/ stays out of the snapshot, or None to keep it."""
    if rel.suffix in (".pt", ".safetensors"):
        return "checkpoint"
    if "raw" in rel.parts:
        return "raw download"
    if rel.suffix not in KEEP_EXT or "progress" in rel.name:
        return "log or run marker"
    if stage in PRIVATE and rel.suffix == ".jsonl":
        return "private: real RAT prompts"
    return None


def build(runs: Path = RUNS, out: Path = RESULTS) -> dict:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    man: dict = {"files": {}, "duplicates": {}, "excluded": {}, "stages": [], "licenses": {}}
    seen: dict[str, str] = {}
    for d in stages(runs):
        man["stages"].append(d.name)
        if d.name in LICENSES:
            man["licenses"][d.name] = LICENSES[d.name]
        for p in sorted(x for x in d.rglob("*") if x.is_file()):
            rel = p.relative_to(runs)
            h, n = sha(p), p.stat().st_size
            why = reason_out(d.name, p.relative_to(d))
            if why is None and n > MAX_BYTES:
                why = "over 10 MB"
            if why is not None:
                man["excluded"][str(rel)] = {"sha256": h, "bytes": n, "reason": why}
            elif h in seen:
                man["duplicates"][str(rel)] = seen[h]
            else:
                seen[h] = str(rel)
                dst = out / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
                man["files"][str(rel)] = {"sha256": h, "bytes": n}
    try:
        git = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        git = "unknown"
    man.update({"git": git, "made_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "total_bytes": sum(v["bytes"] for v in man["files"].values())})
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1, sort_keys=True))
    (out / "README.md").write_text(readme(man))
    return man


def readme(man: dict) -> str:
    L = ["# results/: committed evidence of the distill stages", "",
         "A copy of the finished stages' files from the git-ignored `runs/` folder, made by `python -m tool_lm.distill.snapshot`.",
         "Paths mirror `runs/`: a doc that cites `runs/distill_sNN_x/RESULTS.md` means `results/distill_sNN_x/RESULTS.md` here.", "",
         f"- Stages: {len(man['stages'])} ({', '.join(s.removeprefix('distill_') for s in man['stages'])}).",
         f"- Files: {len(man['files'])}, {man['total_bytes'] / 1e6:.1f} MB; source commit `{man['git']}`.",
         "- `MANIFEST.json`: sha256 of every file; also every file left out, with its sha256 and why; `duplicates` maps a left-out copy to the kept file.",
         "- Check: `python -m tool_lm.distill.snapshot --check`. Retrain students on a CPU and compare: `python -m tool_lm.distill.reproduce --list`.", "",
         "## Left out",
         "- Checkpoints (`*.pt`, `*.safetensors`): rebuilt by `tool_lm.distill.reproduce` from the committed data.",
         "- Raw downloads: fetch MASSIVE and CLINC150 from their sources (links below).",
         "- Per-item files of stages 12 and 13: they contain the owner's real RAT prompts. Only aggregate metrics are kept, so those two stages cannot be re-scored from here.",
         "- Logs, progress files and run markers.", "",
         "## Third-party data (attribution)"]
    L += [f"- `{s}/`: {lic}." for s, lic in sorted(man["licenses"].items())]
    L += ["- Everything else (synthetic requests, rule labels, Qwen3-8B teacher outputs) was generated by this project's code.", ""]
    return "\n".join(L)


def check(out: Path = RESULTS) -> list[str]:
    man = json.loads((out / "MANIFEST.json").read_text())
    bad = [f for f, v in man["files"].items() if not (out / f).exists() or sha(out / f) != v["sha256"]]
    extra = [str(p.relative_to(out)) for p in out.rglob("*") if p.is_file() and p.name not in ("MANIFEST.json", "README.md")
             and str(p.relative_to(out)) not in man["files"]]
    return bad + [f"untracked: {x}" for x in extra]


def resolve(rel: str, out: Path = RESULTS) -> Path:
    """results/ path of a runs/-relative file, following MANIFEST duplicates (e.g. 'distill_s18_valhard/val_hard.frozen.jsonl')."""
    p = out / rel
    if p.exists():
        return p
    dup = json.loads((out / "MANIFEST.json").read_text())["duplicates"].get(rel)
    if dup is None:
        raise FileNotFoundError(f"{rel} is not in the snapshot")
    return out / dup


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        bad = check()
        print("ok" if not bad else "\n".join(bad))
        raise SystemExit(1 if bad else 0)
    man = build()
    print(json.dumps({"stages": len(man["stages"]), "files": len(man["files"]), "MB": round(man["total_bytes"] / 1e6, 1),
                      "duplicates": len(man["duplicates"]), "excluded": len(man["excluded"])}))


if __name__ == "__main__":
    main()
