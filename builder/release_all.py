r"""Build a complete release, step by step, and print the gh commands to publish it.

    cd <your copy of taiko_app>\builder
    python release_all.py --app_version 0.3.0 --data_version 2026.12.1

Your input paths are read from builder\local_paths.json (private, ignored by git; start
from local_paths.example.json).

Steps (all by default; pick some with --steps, e.g. --steps base,release):
  check      inputs exist, the dataset is the new one, PyTorch works, free disk space
  snapshot   copy checkpoint_last.pt to dist\work\checkpoint_snapshot.pt (safe while
             train.py keeps overwriting it) and check the copy loads and matches the dataset
  base       build_base_package.py   -> dist\base\core, dist\base\mods_NM, ... (one per mod combination, 36)
  importer   build_importer_pack.py  -> dist\importer (verified against PyTorch)
  release    make_release.py          -> dist\release, then the gh commands to publish

Interrupted? Run the same command again. The base step continues with the charts it hadn't
done (it keeps its work in dist\base\_work), and the snapshot step then keeps the checkpoint
copy that build was started with, even if train.py has written a newer checkpoint since.
--fresh starts over instead: a new snapshot, and the unfinished base build is discarded.

Safeguards (check step, and before the base step even when the check step is left out): plays_db
and congregal_db must be the files the dataset was built from (meta.json records them), and the
plays database must have star ratings; --allow_other_inputs / --no_star_ratings override them.

Chart lengths (first to last note) come from the .osu files in osu_dir; the check step and the
base step stop if they aren't there (--no_lengths builds without). To add or fix the lengths of
a finished build without recomputing the mod packs: --steps base,release --redo_core.

For a quick trial with a partially trained net, add --limit 200 (only the first 200
charts in the packs) and use a test tag, e.g. --tag v0.0.1-test.

--draft: the printed commands create a DRAFT release (only accounts that can push to the
repository see it), test it with the app (OTR_GITHUB_TOKEN + OTR_TEST_RELEASE=<tag>), and
then make it public and the latest release. See RELEASING.md.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import build_common as C

# ---------------------------------------------------------------------------- your paths
# Read from builder/local_paths.json (private, ignored by git): no local path is ever
# written into the published source code.
_LOCAL = C.HERE / "local_paths.json"


def _load_paths():
    try:
        cfg = json.loads(_LOCAL.read_text(encoding="utf-8"))["paths"]
    except (OSError, ValueError, KeyError):
        return None
    return cfg


_P = _load_paths() or {}
DATASET_DIR = Path(_P["dataset_dir"]) if "dataset_dir" in _P else None
CHECKPOINT = Path(_P["checkpoint"]) if "checkpoint" in _P else None
CONGREGAL_DB = Path(_P["congregal_db"]) if "congregal_db" in _P else None
PLAYS_DB = Path(_P["plays_db"]) if "plays_db" in _P else None
DUMP_DIR = Path(_P["dump_dir"]) if "dump_dir" in _P else None
OSU_DIR = Path(_P["osu_dir"]) if _P.get("osu_dir") else None          # .osu files, for chart lengths
DIST = C.HERE.parent / "dist"
REPO = "FullTablet/osu-taiko-recommender"
STEPS = ["check", "snapshot", "base", "importer", "release"]


def banner(i, n, text):
    print(f"\n{'-' * 78}\n[{i}/{n}] {text}\n{'-' * 78}", flush=True)


def run(script: str, *args):
    cmd = [sys.executable, str(C.HERE / script), *map(str, args)]
    t = time.time()
    r = subprocess.run(cmd, cwd=C.HERE)
    if r.returncode:
        raise SystemExit(f"\n{script} failed (exit code {r.returncode}); fix the problem above and rerun "
                         f"with --steps starting from this step.")
    print(f"({script} took {time.time() - t:.0f} s)")


def _same_path(a, b) -> bool:
    return os.path.normcase(os.path.abspath(str(a))) == os.path.normcase(os.path.abspath(str(b)))


def check_inputs_match(args) -> list[str]:
    """Safeguards (2026-12-10) run before the base step, also when the check step is left out:
      * plays_db and congregal_db in local_paths.json must be the files the dataset was built
        from (its meta.json records them), or the chart list, the skill table and the star
        ratings come from another dump than the model;
      * the plays database must have osu!'s star ratings (beatmap_difficulty), needed for the
        neo ★ scale.
    Stops with a message; --allow_other_inputs / --no_star_ratings skip the two checks.
    Returns the lines printed when everything is fine."""
    import sqlite3

    meta = C.load_dataset_meta(DATASET_DIR)
    lines, problems = [], []
    for key, path in (("plays_db", PLAYS_DB), ("congregal_db", CONGREGAL_DB)):
        used = meta.get(key)
        if not used:
            lines.append(f"{key}: the dataset doesn't record which file it was built from; not compared")
        elif _same_path(used, path):
            lines.append(f"{key}: the same file the dataset was built from")
        else:
            problems.append(f"{key} in {_LOCAL.name} is\n    {path}\n  but the dataset in {DATASET_DIR} was built "
                            f"from\n    {used}")
    if problems and not args.allow_other_inputs:
        raise SystemExit("error: the build's inputs don't match the dataset:\n  " + "\n  ".join(problems)
                         + f"\nFix the path(s) in {_LOCAL.name}, or add --allow_other_inputs if this is on purpose "
                           "(e.g. the files were moved).")
    if problems:
        lines += ["--allow_other_inputs: building anyway, although " + p.replace("\n", " ") for p in problems]
    conn = sqlite3.connect(f"file:{Path(PLAYS_DB).as_posix()}?mode=ro", uri=True)
    try:
        has = conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'beatmap_difficulty'").fetchone()
        n_sr = conn.execute("SELECT COUNT(*) FROM beatmap_difficulty").fetchone()[0] if has else 0
    finally:
        conn.close()
    if n_sr == 0 and not args.no_star_ratings:
        raise SystemExit(f"error: {PLAYS_DB} has no star ratings (no beatmap_difficulty table, or it's empty), so the "
                         "core would have no ★ values and no neo ★ scale. Point plays_db at a plays database built "
                         "by plays_db.py from a dump with osu_beatmap_difficulty.sql, or add --no_star_ratings to "
                         "build without them (the app then shows percentiles).")
    lines.append(f"star ratings in the plays database: {n_sr:,}" if n_sr else
                 "--no_star_ratings: building without star ratings")
    return lines


def step_check(args):
    if None in (DATASET_DIR, CHECKPOINT, CONGREGAL_DB, PLAYS_DB, DUMP_DIR):
        raise SystemExit(f"{_LOCAL} is missing or incomplete: copy local_paths.example.json to local_paths.json "
                         "and fill in your paths")
    missing = [p for p in (CHECKPOINT, DATASET_DIR / "meta.json", DATASET_DIR / "player_roster.json",
                           DATASET_DIR / "player.db", CONGREGAL_DB, PLAYS_DB,
                           DUMP_DIR / "osu_beatmaps.sql", DUMP_DIR / "osu_beatmapsets.sql") if not p.exists()]
    if missing:
        raise SystemExit("missing input files:\n  " + "\n  ".join(map(str, missing)))
    if C.missing_code_message():
        raise SystemExit(C.missing_code_message())
    print(f"code: difficulty_nn and taiko_pipeline from {C.CODE_DIR}")
    if args.no_lengths:
        print("--no_lengths: the charts will have no length")
    elif OSU_DIR is None or not OSU_DIR.is_dir():
        raise SystemExit(f"error: osu_dir in {_LOCAL.name} is missing or the folder doesn't exist"
                         + (f" ({OSU_DIR})" if OSU_DIR is not None else "") + ".\nThe chart lengths (first to last "
                         "note) come from the .osu files: set osu_dir to the folder with the <beatmap_id>.osu files "
                         "(data.ppy.sh osu_files), or add --no_lengths to build without lengths.")
    else:
        n_osu = sum(1 for _ in zip(range(1000), OSU_DIR.glob("*.osu")))
        print(f"osu_dir: {OSU_DIR} ({n_osu if n_osu < 1000 else '1,000+'} .osu files at its top level)")
    meta = C.load_dataset_meta(DATASET_DIR)              # refuses the old dataset format
    print(f"dataset: {meta['num_charts']:,} charts, {meta['total_plays']:,} plays, roster {meta['num_players']:,}")
    for line in check_inputs_match(args):
        print(line)
    try:
        import torch
    except ImportError:
        raise SystemExit("PyTorch is not available in this Python; run this with the python you use for train.py")
    print(f"PyTorch {torch.__version__}, CUDA {'available' if torch.cuda.is_available() else 'NOT available (slow)'}")
    DIST.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(DIST).free / 2**30
    print(f"free space where dist is: {free:,.1f} GB")
    if free < 30:
        print("WARNING: less than 30 GB free; the 37 chart packs take about 10 GB, their release zips about as "
              "much again, plus the checkpoint snapshot")
    import git_setup

    probs = git_setup.problems(git_setup.git_state(), REPO)
    if probs:
        print("NOTE: the git repository isn't ready for publishing yet (building continues):\n  - "
              + "\n  - ".join(probs) + "\n  fix it any time before publishing with: python git_setup.py --apply")
    else:
        print("git repository: ready")


def step_snapshot(args):
    import torch

    work = DIST / "work"
    snap_existing = work / "checkpoint_snapshot.pt"
    if (DIST / "base" / "_work" / "state.json").exists() and snap_existing.exists() and not args.fresh:
        print(f"an unfinished base build is in {DIST / 'base' / '_work'}: keeping the checkpoint snapshot it was "
              "started with, so it continues where it stopped (add --fresh to start over with the current "
              "checkpoint)")
        return
    work.mkdir(parents=True, exist_ok=True)
    snap = work / "checkpoint_snapshot.pt"
    for attempt in range(1, 7):
        shutil.copyfile(CHECKPOINT, snap)
        try:
            ckpt = torch.load(snap, map_location="cpu", weights_only=False)
            break
        except Exception as e:                                          # noqa: BLE001 - caught mid-write
            print(f"  the copy doesn't load ({e.__class__.__name__}); train.py may be writing it. retry in 30 s")
            time.sleep(30)
    else:
        raise SystemExit("couldn't get a complete copy of the checkpoint")
    if not C.checkpoint_is_judgments(ckpt):
        raise SystemExit(C.OLD_HEAD_MESSAGE)
    meta = json.loads((DATASET_DIR / "meta.json").read_text())
    if ckpt["config"]["num_players"] != meta["num_players"]:
        raise SystemExit(f"checkpoint has {ckpt['config']['num_players']} players but the dataset roster has "
                         f"{meta['num_players']}: wrong checkpoint/dataset pair")
    info = {"source": str(CHECKPOINT), "step": ckpt.get("step"), "skill_only_iters": ckpt.get("skill_only_iters"),
            "copied": time.strftime("%Y-%m-%d %H:%M:%S")}
    (work / "checkpoint_snapshot.json").write_text(json.dumps(info, indent=2))
    print(f"snapshot of step {info['step']:,} -> {snap}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--app_version", required=True, help="e.g. 0.1.0")
    ap.add_argument("--data_version", required=True, help="version of the packages, e.g. 2026.12.1")
    ap.add_argument("--fresh", action="store_true",
                    help="start over: new checkpoint snapshot, discard an unfinished base build")
    ap.add_argument("--tag", help="release tag (default v<app_version>)")
    ap.add_argument("--no_lengths", action="store_true", help="build without chart lengths (no osu_dir)")
    ap.add_argument("--allow_other_inputs", action="store_true",
                    help="build even if plays_db / congregal_db aren't the files the dataset was built from")
    ap.add_argument("--no_star_ratings", action="store_true",
                    help="build even if the plays database has no star ratings (no ★, no neo ★ scale)")
    ap.add_argument("--redo_core", action="store_true",
                    help="base step: make the core pack again (e.g. to add the chart lengths); finished mod packs "
                         "are kept, so it takes minutes, not hours")
    ap.add_argument("--draft", action="store_true",
                    help="print the commands for a draft release: only you can see it until you make it public "
                         "(test it with OTR_GITHUB_TOKEN + OTR_TEST_RELEASE)")
    ap.add_argument("--steps", default=",".join(STEPS), help="comma-separated subset of " + ",".join(STEPS))
    ap.add_argument("--limit", type=int, help="only the first N charts in the chart packs (trial runs)")
    ap.add_argument("--previous", help="previous versions.json (when rebuilding only some packages)")
    args = ap.parse_args(argv)
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    bad = [s for s in steps if s not in STEPS]
    if bad:
        ap.error(f"unknown step(s) {bad}")
    tag = args.tag or f"v{args.app_version}"
    snap = DIST / "work" / "checkpoint_snapshot.pt"
    t0 = time.time()
    for i, step in enumerate(steps, 1):
        if step == "check":
            banner(i, len(steps), "checking inputs")
            step_check(args)
        elif step == "snapshot":
            banner(i, len(steps), f"copying the checkpoint ({CHECKPOINT.name})")
            step_snapshot(args)
        elif step == "base":
            banner(i, len(steps), "building the ranked-chart packages (core + one per mod combination)")
            if "check" not in steps:                  # the input safeguards run anyway (they take a second)
                for line in check_inputs_match(args):
                    print(line)
            extra = ["--limit", args.limit] if args.limit else []
            osu = ["--osu_dir", OSU_DIR] if OSU_DIR is not None else []
            run("build_base_package.py", "--checkpoint", snap, "--dataset_dir", DATASET_DIR,
                "--congregal_db", CONGREGAL_DB, "--plays_db", PLAYS_DB, "--dump_dir", DUMP_DIR, *osu,
                "--version", args.data_version, "--out", DIST / "base", "--overwrite",
                *(["--restart"] if args.fresh else []), *(["--no_lengths"] if args.no_lengths else []),
                *(["--redo_core"] if args.redo_core else []), *extra)
        elif step == "importer":
            banner(i, len(steps), "building the importer pack (note subnet for NumPy)")
            run("build_importer_pack.py", "--checkpoint", snap, "--dataset_dir", DATASET_DIR,
                "--version", args.data_version, "--out", DIST / "importer", "--congregal_db", CONGREGAL_DB,
                "--overwrite")
        elif step == "release":
            banner(i, len(steps), "packaging the release")
            extra = ["--previous", args.previous] if args.previous else []
            base = ["--base", DIST / "base"] if (DIST / "base" / "core" / "manifest.json").exists() else []
            imp = ["--importer", DIST / "importer"] if (DIST / "importer" / "manifest.json").exists() else []
            run("make_release.py", "--repo", REPO, "--tag", tag, "--app_version", args.app_version,
                "--out", DIST / "release", *base, *imp, *extra, *(["--draft"] if args.draft else []))
    print(f"\nall steps done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
