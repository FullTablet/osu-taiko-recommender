r"""Build the ranked-chart packages: the core pack (chart list + metadata + skill quantile
table) and one pack per mod combination, all 36 (that combination's per-note values).

    python build_base_package.py ^
        --checkpoint <dataset>\checkpoint_last.pt --dataset_dir <dataset> ^
        --congregal_db <congregals.sqlite> --plays_db <taiko_plays.sqlite> ^
        --dump_dir <data.ppy.sh dump folder> --osu_dir <data.ppy.sh osu_files folder> ^
        --version 2026.12.1 --out ..\dist\base

Output (one folder per package, each with its manifest.json):
    <out>\core\          charts.sqlite (charts, no per-note values), skill_quantiles.json
    <out>\mods_NM\ ... <out>\mods_HDHRHTFL\   variants.sqlite, one per combination (36: the common
                                         NM HD HR DT HDHR HDDT HT EZ first, then the other 28)
    <out>\build_report.txt

Resumable (2026-11-30): the work happens in <out>\_work, committed every few hundred charts.
If the build stops (Ctrl+C, crash, power cut), run the same command again: it checks that
the checkpoint (model id), --version and --bits are the same and continues with the charts
not done yet (chart ids are fixed by the sorted beatmap IDs, so redoing a chart replaces it).
Finished packages are skipped too (their combinations aren't computed again), and each mod
pack's work file is deleted as soon as its package is written, so the disk peak stays near one
copy of the packs (about 10 GB for the full set). --restart discards an unfinished build;
--overwrite replaces finished packages of another build. <out>\_work is deleted when everything
is done.

Charts: every beatmap with playmode 1 and approved 1 or 2 (taiko_plays.sqlite's
beatmaps.eligible) that has congregal values for the 8 common mod combinations (a chart missing
a rarer combination in the congregal database is left out of that pack only, and the report
counts them). Metadata comes from the
dump's osu_beatmaps.sql / osu_beatmapsets.sql; the length (first to last note, breaks
included) is read from the chart's .osu file in --osu_dir (checked on a sample before the build
starts; --no_lengths builds without; --redo_core remakes only the core, e.g. to add them). The per-note values of the
great/ok/miss model (slope_a, slope_b, bias_a, bias_b) come from the checkpoint's note
subnet (PyTorch, GPU if available), --mods_per_pass mod combinations of a chart per pass, stored
quantized (--bits). The checkpoint must have the great/ok/miss head (convert an old one with
difficulty_nn/convert_to_judgments.py).

Star ratings: osu!'s own (beatmap_difficulty in taiko_plays.sqlite, from the dump's
osu_beatmap_difficulty.sql) are copied into the core's star_ratings table (chart_id, mods,
star_rating). From them and the finished mod packs, <out>\core\star_scale.json: the "neo ★"
scale (skill quantile <-> star-rating-like value, taiko_core/starscale.py), built from the
balanced skill quantile at which 98% of the notes are hit (2% missed) of every chart and mod
combination without visual mods that has a star rating (computed in --workers processes). A
finished core whose star_scale.json is of an older kind (the 98%-accuracy scale before
2026-12-10) is made again automatically, like --redo_core; the mod packs are kept.

Skill quantiles: for every play in taiko_plays.sqlite whose player has a skill
row, the player's skill at the time of the play (per-player time axis from
player.db, interpolated between keyframes exactly like the model) -> 1000
keypoints per dimension, tail slopes over the outer 1%.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import time
from pathlib import Path

import numpy as np

import build_common as C

CORE_FILES = ["charts.sqlite", "skill_quantiles.json"]
STAR_FILE = "star_scale.json"            # optional: only with star ratings (taiko_core/starscale.py)
MOD_FILE = "variants.sqlite"
COMMIT_EVERY = 200                       # charts between commits (what an interruption can lose)


# --------------------------------------------------------------------------- metadata
def load_metadata(dump_dir: Path, wanted: set[int]) -> dict[int, dict]:
    import plays_db as P

    def rows(path, table, cols_wanted):
        cols = P.read_columns(path, table)
        idx = {c: cols.index(c) for c in cols_wanted}
        rx = P.row_regex(len(cols))
        for payload, _ in P.iter_insert_payloads(path, table):
            for g in P.iter_rows(payload, rx):
                yield {c: g[i] for c, i in idx.items()}

    maps = {}
    for r in rows(dump_dir / "osu_beatmaps.sql", "osu_beatmaps",
                  ["beatmap_id", "beatmapset_id", "version", "diff_drain",
                   "diff_overall", "bpm", "approved", "checksum"]):
        bid = int(r["beatmap_id"])
        if bid in wanted:
            maps[bid] = dict(beatmap_id=bid, beatmapset_id=P.sql_int(r["beatmapset_id"]),
                             version=P.sql_str(r["version"]),
                             hp=float(r["diff_drain"]), od=float(r["diff_overall"]), bpm=float(r["bpm"]),
                             status=int(r["approved"]), file_md5=P.sql_str(r["checksum"]))
    sets = {m["beatmapset_id"] for m in maps.values()}
    set_info = {}
    for r in rows(dump_dir / "osu_beatmapsets.sql", "osu_beatmapsets",
                  ["beatmapset_id", "artist", "artist_unicode", "title", "title_unicode", "creator", "source", "tags"]):
        sid = int(r["beatmapset_id"])
        if sid in sets:
            set_info[sid] = {k: P.sql_str(r[k]) for k in
                             ("artist", "artist_unicode", "title", "title_unicode", "creator", "source", "tags")}
    for m in maps.values():
        m.update(set_info.get(m["beatmapset_id"], {}))
    return maps


# --------------------------------------------------------------------------- lengths
class OsuFiles:
    """Finds a beatmap's .osu file: <osu_dir>/<beatmap_id>.osu (data.ppy.sh's osu_files
    layout), else any file with that name below osu_dir."""

    def __init__(self, osu_dir: Path | None):
        self.dir = Path(osu_dir) if osu_dir else None
        self._index: dict[str, Path] | None = None

    def path(self, bid: int) -> Path | None:
        if self.dir is None:
            return None
        p = self.dir / f"{bid}.osu"
        if p.is_file():
            return p
        if self._index is None:
            self._index = {f.name.lower(): f for f in self.dir.rglob("*.osu")}
        return self._index.get(f"{bid}.osu")


def note_span(path: Path) -> tuple[float, str] | None:
    """(seconds from first to last note, file md5) with the app's own .osu parser."""
    from taiko_core.importer import note_span_seconds
    from taiko_core.osu.osu_reader import read_osu_file
    from taiko_core.osu.taiko_bo import parse_taiko_chart

    try:
        chart = parse_taiko_chart(read_osu_file(path))
    except Exception:                                                       # noqa: BLE001
        return None
    return note_span_seconds(chart.circle_times), chart.file_md5


def check_osu_dir(osu_dir, bids: list[int], no_lengths: bool, log, sample: int = 200, need: float = 0.9,
                  _span=note_span):
    """OsuFiles for the chart lengths, after checking on a sample of the charts that their .osu
    files are there and readable; stops (before any long computation) if they aren't. Before
    2026-12-01 a wrong --osu_dir only gave a line in the report, and a whole build came out
    without lengths."""
    if no_lengths:
        log("--no_lengths: the charts get no length (shown blank)")
        return OsuFiles(None)
    if osu_dir is None:
        raise SystemExit("error: no --osu_dir. The chart lengths (first to last note) come from the .osu files: "
                         "pass the folder with <beatmap_id>.osu files (data.ppy.sh osu_files), or --no_lengths to "
                         "build without lengths")
    d = Path(osu_dir)
    if not d.is_dir():
        raise SystemExit(f"error: the --osu_dir folder doesn't exist: {d}\nThe chart lengths (first to last note) "
                         "come from the .osu files: point it (osu_dir in builder\\local_paths.json) at the folder "
                         "with the <beatmap_id>.osu files, or pass --no_lengths to build without lengths")
    files = OsuFiles(d)
    import random

    pick = random.Random(0).sample(bids, min(sample, len(bids)))
    found = [b for b in pick if files.path(b) is not None]
    tried = found[:50]
    readable = [b for b in tried if _span(files.path(b)) is not None]
    if len(found) < need * len(pick):
        missing = [b for b in pick if b not in set(found)][:5]
        raise SystemExit(f"error: only {len(found)} of {len(pick)} sampled charts have a .osu file in {d} (looked "
                         f"for <beatmap_id>.osu there and in its subfolders; missing e.g. "
                         f"{', '.join(f'{b}.osu' for b in missing)}). Point --osu_dir at the right folder, or pass "
                         "--no_lengths to build without lengths")
    if len(readable) < need * len(tried):
        raise SystemExit(f"error: only {len(readable)} of {len(tried)} sampled .osu files in {d} could be read "
                         "as taiko charts; check the folder, or pass --no_lengths to build without lengths")
    log(f".osu files for the lengths: {len(found)} of {len(pick)} sampled charts found, {len(readable)} of "
        f"{len(tried)} read")
    return files


def add_star_ratings(core, plays_db: Path, chart_id_of: dict[int, int], log) -> int:
    """Copy osu!'s star ratings (beatmap_difficulty in taiko_plays.sqlite, from the dump's
    osu_beatmap_difficulty.sql) of the ranked charts into the core's star_ratings table."""
    conn = sqlite3.connect(f"file:{Path(plays_db).as_posix()}?mode=ro", uri=True)
    try:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'beatmap_difficulty'").fetchone() \
                is None:
            log("star ratings: none (the plays database has no beatmap_difficulty table: rebuild it with plays_db.py "
                "from a dump that has osu_beatmap_difficulty.sql)")
            return 0
        rows = [(chart_id_of[b], m, v) for b, m, v in
                conn.execute("SELECT beatmap_id, mods, star_rating FROM beatmap_difficulty") if b in chart_id_of]
    finally:
        conn.close()
    core.put_star_ratings(rows)
    n_charts = len({r[0] for r in rows})
    log(f"star ratings: {len(rows):,} values for {n_charts:,} of {len(chart_id_of):,} charts")
    return len(rows)


def _q98_job(job):
    """Worker: q98 (balanced quantile for hitting 98% of the notes) of the given charts of one
    mod pack (read-only)."""
    variants_path, mods, chart_ids, table_json = job
    from taiko_core.chartdb import ChartDB
    from taiko_core.quantiles import QuantileTable
    from taiko_core.starscale import chart_q98

    table = QuantileTable.from_json(table_json)
    db = ChartDB(variants_path, readonly=True)
    out = []
    try:
        for cid in chart_ids:
            prm = db.variant(cid, mods)
            if prm is not None and len(prm):
                out.append((cid, chart_q98(prm, table)))
    finally:
        db.close()
    return mods, out


def build_star_scale(core, out: Path, qt, workers: int, log):
    """star_scale.json (taiko_core/starscale.py): q98 (the balanced skill quantile at which 98% of
    the notes are hit) of every ranked chart and mod combination
    without visual mods that has an osu! star rating, read from the finished mod packs, paired
    by rank with those star ratings. Returns the StarScale, or None without star ratings."""
    from concurrent.futures import ProcessPoolExecutor

    from taiko_core.packages import mod_kind
    from taiko_core.starscale import Q_LIMIT, VISUAL_MODS, StarScale

    by_mods: dict[int, dict[int, float]] = {}
    for cid, mods, sr in core.conn.execute("SELECT chart_id, mods, star_rating FROM star_ratings"):
        if not mods & VISUAL_MODS and sr is not None and np.isfinite(sr):
            by_mods.setdefault(int(mods), {})[int(cid)] = float(sr)
    jobs, skipped_mods = [], []
    for mods, srs in sorted(by_mods.items()):
        path = out / mod_kind(mods) / MOD_FILE
        if not path.exists():
            skipped_mods.append(mods)               # e.g. a combination osu! has but we don't ship
            continue
        ids = sorted(srs)
        step = max(1, len(ids) // 4)                # a few jobs per mod pack, for the worker pool
        jobs += [(str(path), mods, ids[i:i + step], qt.to_json()) for i in range(0, len(ids), step)]
    if not jobs:
        log("star scale: no ranked chart has an osu! star rating, so no star_scale.json (the app shows "
            "percentiles)")
        return None
    t0 = time.time()
    n_jobs = sum(len(j[2]) for j in jobs)
    q98, stars, out_of_range = [], [], 0
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
            results = list(ex.map(_q98_job, jobs))
    else:
        results = [_q98_job(j) for j in jobs]
    for mods, pairs in results:
        for cid, q in pairs:
            if not np.isfinite(q) or abs(q) >= Q_LIMIT:
                out_of_range += 1
                continue
            q98.append(q)
            stars.append(by_mods[mods][cid])
    if len(q98) < 2:
        log("star scale: fewer than two usable charts, no star_scale.json")
        return None
    from taiko_core.mods import mods_label

    scale = StarScale.from_pairs(q98, stars, meta={
        "n_pairs": len(q98), "mods": [mods_label(m) for m in sorted(by_mods) if m not in skipped_mods]})
    qs = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    log(f"star scale (basis: {scale.meta['target_hit_rate']:.0%} of the notes hit): {len(q98):,} chart/mod pairs ({n_jobs:,} with a star rating, {out_of_range} without a "
        f"98%-hit quantile in range) over {', '.join(scale.meta['mods'])}"
        + (f" (no mod pack for {', '.join(mods_label(m) for m in skipped_mods)})" if skipped_mods else "")
        + f", in {time.time() - t0:.0f}s; neo ★ at skill quantile 0 / 0.25 / 0.5 / 0.75 / 1: "
        + " / ".join(f"{v:.2f}" for v in scale.neo_star(qs)))
    return scale


# --------------------------------------------------------------------------- skill per play
def play_skills(plays_db: Path, dataset_dir: Path, table: np.ndarray, log) -> np.ndarray:
    roster = {int(k): v for k, v in json.loads((dataset_dir / "player_roster.json").read_text())["mapping"].items()}
    pconn = sqlite3.connect(dataset_dir / "player.db")
    span = {u: (f, s) for u, f, s in pconn.execute("SELECT user_id, first_play_unix, span_s FROM players")}
    pconn.close()
    conn = sqlite3.connect(f"file:{plays_db.as_posix()}?mode=ro", uri=True)
    n = conn.execute("SELECT COUNT(*) FROM plays").fetchone()[0]
    users = np.empty(n, np.int64)
    ended = np.empty(n, np.int64)
    cur = conn.execute("SELECT user_id, ended_at FROM plays")
    i = 0
    while True:
        rows = cur.fetchmany(500_000)
        if not rows:
            break
        a = np.array(rows, np.int64)
        users[i:i + len(a)], ended[i:i + len(a)] = a[:, 0], a[:, 1]
        i += len(a)
    conn.close()
    uu, inv = np.unique(users, return_inverse=True)
    idx = np.array([roster.get(int(u), -1) for u in uu])
    first = np.array([span.get(int(u), (0, 0))[0] for u in uu], np.float64)
    sp = np.array([span.get(int(u), (0, 0))[1] for u in uu], np.float64)
    ok_user = (idx >= 0) & np.array([int(u) in span for u in uu])
    keep = ok_user[inv]
    log(f"plays: {n:,}; with a skill row: {keep.sum():,} ({(~ok_user).sum():,} players without one skipped)")
    pi = inv[keep]
    t = (ended[keep] - first[pi]) / np.where(sp[pi] > 0, sp[pi], 1.0)
    t = np.where(sp[pi] > 0, t, 0.0).clip(0.0, 1.0)                     # the model clamps to [0, 1] too
    k = table.shape[1]
    pos = t * (k - 1)
    f0 = np.floor(pos).astype(np.int64)
    f1 = np.minimum(f0 + 1, k - 1)
    frac = (pos - f0)[:, None]
    rows = idx[pi]
    return (1.0 - frac) * table[rows, f0] + frac * table[rows, f1]


# --------------------------------------------------------------------------- main
def finished(folder: Path, model_id: str, version: str, limit=None) -> bool:
    """A finished package of this build (same model, version and --limit) with all its files."""
    try:
        m = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (m.get("model_id") == model_id and m.get("version") == version and m.get("limit") == limit
            and all((folder / f).exists() for f in m.get("files", {})))


def stale_star_scale(core_folder: Path) -> bool:
    """A finished core whose star_scale.json the app would reject (older kind or damaged)."""
    from taiko_core.starscale import is_current_file

    path = core_folder / STAR_FILE
    return path.exists() and not is_current_file(path)


def remove_db_file(path: Path):
    for p in (path, Path(f"{path}-journal"), Path(f"{path}-wal"), Path(f"{path}-shm")):
        p.unlink(missing_ok=True)


def build(args):
    import torch

    from build_training_data import CongregalReader, MODS_RADIX
    from taiko_core.chartdb import ChartDB
    from taiko_core.mods import COMMON_MODS, PACK_MODS, mods_label
    from taiko_core.packages import CORE, kind_mods, mod_kind
    from taiko_core.quantiles import QuantileTable
    from taiko_core.skill import NoteParams

    t0 = time.time()
    report = []

    def log(msg):
        print(msg, flush=True)
        report.append(msg)

    dataset = Path(args.dataset_dir)
    meta = C.load_dataset_meta(dataset)
    mean = np.asarray(meta["object_feature_mean"], np.float64)
    std = np.asarray(meta["object_feature_std"], np.float64)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = C.load_checkpoint_model(args.checkpoint, device)
    model_id = C.compute_model_id(ckpt, mean, std)
    out = Path(args.out)
    work = out / "_work"
    mod_kinds = [mod_kind(m) for m in PACK_MODS]
    kinds = mod_kinds + [CORE]                        # the core last: it's what marks charts as done
    log(f"model id {model_id}, version {args.version}, device {device}")

    def is_done(kind):
        return finished(out / kind, model_id, args.version, args.limit)

    if args.redo_core and (out / CORE).exists() and not work.exists():
        # e.g. to add the lengths: the mod packs stay (same chart ids), only the core is made again
        log(f"--redo_core: removing {out / CORE}; finished mod packs are kept")
        shutil.rmtree(out / CORE)
    elif stale_star_scale(out / CORE) and not work.exists():
        log(f"the finished core's {STAR_FILE} is of an older kind (not the 98%-hit-rate scale): remaking "
            f"only the core ({out / CORE}); finished mod packs are kept")
        shutil.rmtree(out / CORE)

    # ---- what's there already ---------------------------------------------------------------
    if all(is_done(k) for k in kinds) and not work.exists():
        log(f"all {len(kinds)} packages of this build are already in {out}; nothing to do")
        return {k: json.loads((out / k / "manifest.json").read_text()) for k in kinds}
    want = dict(model_id=model_id, version=args.version, bits=args.bits, limit=args.limit,
                mods=list(PACK_MODS), pipeline_version=C.PIPELINE_VERSION)
    state_path = work / "state.json"
    if work.exists():
        try:
            have = json.loads(state_path.read_text())
        except (OSError, ValueError):
            have = None
        if have != want:
            if not args.restart:
                raise SystemExit(
                    f"error: {work} holds an unfinished build of another checkpoint/version/settings "
                    f"({(have or {}).get('model_id', '?')}, version {(have or {}).get('version', '?')}). Run with "
                    "the same checkpoint and --version to resume it, or add --restart to discard it "
                    "(release_all.py: --fresh).")
            log("--restart: discarding the unfinished build")
            shutil.rmtree(work)
        else:
            log(f"resuming the unfinished build in {work}")
    other = [k for k in kinds if (out / k / "manifest.json").exists() and not is_done(k)]
    if other and not args.overwrite:
        raise SystemExit(f"error: {out} already has packages of another build ({', '.join(other)}); pass "
                         "--overwrite to replace them")
    work.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(want, indent=2))

    # ---- charts ----------------------------------------------------------------------------
    conn = sqlite3.connect(f"file:{Path(args.plays_db).as_posix()}?mode=ro", uri=True)
    eligible = {r[0] for r in conn.execute("SELECT beatmap_id FROM beatmaps WHERE eligible = 1")}
    conn.close()
    reader = CongregalReader(args.congregal_db)
    cindex = reader.index()
    by_bid, n_notes = {}, {}
    for key, (md5, n, legacy) in cindex.items():
        bid, mods = key // MODS_RADIX, key % MODS_RADIX
        if bid in eligible and n > 0:
            by_bid.setdefault(bid, {})[mods] = md5
            if mods == 0:
                n_notes[bid] = n
    del cindex
    bids = sorted(b for b, m in by_bid.items() if all(x in m for x in COMMON_MODS))
    log(f"eligible beatmaps: {len(eligible):,}; with congregal values for the common mod combinations: "
        f"{len(bids):,} ({len(eligible) - len(bids):,} missing)")
    if args.limit:
        bids = bids[:args.limit]
    chart_id_of = {bid: i + 1 for i, bid in enumerate(bids)}          # fixed: resuming replaces, never duplicates
    lacking = {m: sum(1 for b in bids if m not in by_bid[b]) for m in PACK_MODS}
    if any(lacking.values()):
        log("charts without congregal values for a combination (left out of that pack): "
            + ", ".join(f"{mods_label(m)} {n:,}" for m, n in lacking.items() if n))
    osu_files = check_osu_dir(args.osu_dir, bids, args.no_lengths, log)
    pending = [m for m in PACK_MODS if not is_done(mod_kind(m))]       # mod packs still to write
    if len(pending) < len(PACK_MODS):
        log(f"mod packs already finished: {len(PACK_MODS) - len(pending)} of {len(PACK_MODS)} "
            "(their combinations aren't computed again)")

    base_meta = {"model_id": model_id, "version": args.version, "bits": args.bits,
                 "pipeline_version": C.PIPELINE_VERSION}
    core = ChartDB(work / "core.sqlite", create_meta=dict(base_meta, kind="core"))
    mdbs = {m: ChartDB(work / f"{mod_kind(m)}.sqlite", create_meta=dict(base_meta, kind="mods", mods=m))
            for m in pending}
    done = core.chart_ids()
    have = {m: db.variant_chart_ids(m) for m, db in mdbs.items()}
    todo = [b for b in bids if chart_id_of[b] not in done
            or any(chart_id_of[b] not in have[m] for m in pending if m in by_bid[b])]
    del have
    log(f"charts: {len(bids):,} in total, {len(bids) - len(todo):,} already done, {len(todo):,} to compute")

    def compute(bid, mods_list):
        """{mods: NoteParams} for the combinations of mods_list the chart has congregal values for."""
        md5 = by_bid[bid][0]
        mods_list = [m for m in mods_list if m in by_bid[bid]]
        feats = reader.chart_features(md5, mods_list, "congregal")
        res = {}
        for i in range(0, len(mods_list), args.mods_per_pass):        # bounded GPU memory on long charts
            chunk = mods_list[i:i + args.mods_per_pass]
            x = np.stack([((feats[m].astype(np.float64) - mean) / std).astype(np.float32) for m in chunk])
            with torch.no_grad():
                o = model.object_subnet(torch.from_numpy(x).to(device))
            arr = {k: o[k].float().cpu().numpy() for k in ("slope_a", "slope_b", "bias_a", "bias_b")}
            for j, m in enumerate(chunk):
                res[m] = NoteParams(arr["slope_a"][j], arr["slope_b"][j], arr["bias_a"][j], arr["bias_b"][j])
        return md5, res

    def commit_all():
        for db in mdbs.values():            # values first, then the chart rows that mark a chart as done
            db.commit()
        core.commit()

    if todo:
        metadata = load_metadata(Path(args.dump_dir), set(todo))
        log(f"metadata found for {len(metadata):,} of the {len(todo):,} beatmaps to compute")
        no_file, unreadable = [], []
        last = t_start = time.time()
        try:
            for i, bid in enumerate(todo):
                md5, variants = compute(bid, pending) if pending else (by_bid[bid][0], {})
                info = dict(metadata.get(bid, {"beatmap_id": bid}))
                info.setdefault("file_md5", md5)
                path = osu_files.path(bid)
                span = note_span(path) if path is not None else None
                info["length_s"] = span[0] if span is not None else None
                if span is None and not args.no_lengths:
                    (no_file if path is None else unreadable).append(bid)
                info["n_notes"] = n_notes.get(bid) or len(next(iter(variants.values())))
                cid = chart_id_of[bid]
                for m, params in variants.items():
                    mdbs[m].put_variants(cid, {m: params}, commit=False)
                core.add_chart(info, {}, commit=False, chart_id=cid)
                now = time.time()
                if (i + 1) % COMMIT_EVERY == 0 or i + 1 == len(todo):
                    commit_all()
                if now - last > 10 or i + 1 == len(todo):
                    last = now
                    rate = (i + 1) / max(now - t_start, 1e-9)
                    print(f"  charts: {len(bids) - len(todo) + i + 1:,}/{len(bids):,} "
                          f"({rate:.1f}/s, about {(len(todo) - i - 1) / max(rate, 1e-9) / 60:.0f} min left)", flush=True)
        except KeyboardInterrupt:
            commit_all()
            for db in (core, *mdbs.values()):
                db.close()
            with open(work / "report.txt", "a", encoding="utf-8") as f:        # kept for the final report
                f.write("\n".join(report + ["(interrupted)"]) + "\n")
            raise SystemExit(f"\ninterrupted: the charts done so far are saved in {work}. Run the same command "
                             "again to continue.") from None
        if no_file or unreadable:
            log(f"charts computed in this run without a length: no .osu file {len(no_file):,}"
                + (f" (e.g. {', '.join(map(str, no_file[:5]))})" if no_file else "")
                + f"; .osu file not readable as a taiko chart {len(unreadable):,}"
                + (f" (e.g. {', '.join(map(str, unreadable[:5]))})" if unreadable else ""))
    commit_all()
    n_charts = core.count()
    n_len = core.conn.execute("SELECT COUNT(*) FROM charts WHERE length_s IS NOT NULL").fetchone()[0]
    log(f"lengths (first to last note) from .osu files: {n_len:,} of {n_charts:,} charts "
        f"({n_charts - n_len:,} shown blank)")

    # ---- skill quantiles -------------------------------------------------------------------
    qpath = work / "skill_quantiles.json"
    if qpath.exists():
        qt = QuantileTable.from_json(qpath.read_text(encoding="utf-8"))
        log("skill quantiles: already computed")
    else:
        table = ckpt["model"]["skill_subnet.table"].float().numpy()
        samples = play_skills(Path(args.plays_db), dataset, table, log)
        qt = QuantileTable.from_samples(samples, keypoints=args.keypoints, tail=args.tail)
        qt.meta.update(model_id=model_id, version=args.version)
        tmp = qpath.with_suffix(".tmp")
        tmp.write_text(qt.to_json(), encoding="utf-8")
        tmp.replace(qpath)
    for d in range(qt.D):
        v = qt.values[d]
        log(f"skill dim {d + 1}: q0 {v[0]:.3f}  q0.5 {v[len(v) // 2]:.3f}  q1 {v[-1]:.3f}  "
            f"tail slopes {qt.slope_low[d]:.3f} / {qt.slope_high[d]:.3f}")

    # ---- finish each package (compacted copy + manifest); finished ones are skipped ---------
    # A mod pack's work file is deleted right after its package is written (disk space); the core
    # comes last, so an interruption here resumes with the core's chart list intact.
    if not is_done(CORE):
        core.set_meta(star_ratings=add_star_ratings(core, Path(args.plays_db), chart_id_of, log))
    core.set_meta(n_charts=n_charts)
    manifests = {}
    for kind in kinds:
        folder = out / kind
        if is_done(kind):
            manifests[kind] = json.loads((folder / "manifest.json").read_text())
            continue
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        extra = {"n_charts": n_charts, "limit": args.limit}
        if kind == CORE:
            # the star scale reads the finished mod packs, so it's made here, after all of them
            scale = build_star_scale(core, out, qt, args.workers, log)
            core.conn.execute("VACUUM INTO ?", (str(folder / CORE_FILES[0]),))
            shutil.copyfile(qpath, folder / CORE_FILES[1])
            files = list(CORE_FILES)
            if scale is not None:
                (folder / STAR_FILE).write_text(scale.to_json(), encoding="utf-8")
                files.append(STAR_FILE)
        else:
            m = kind_mods(kind)
            db = mdbs.pop(m)
            db.conn.execute("VACUUM INTO ?", (str(folder / MOD_FILE),))
            extra.update(n_charts=db.count_variants(m), mods=m, mods_label=mods_label(m))
            db.close()
            files = [MOD_FILE]
        manifests[kind] = C.write_manifest(folder, kind, args.version, model_id, files, extra)
        if kind != CORE:
            remove_db_file(work / f"{kind}.sqlite")
        log(f"{kind}: {sum(f['size'] for f in manifests[kind]['files'].values()) / 2**20:,.1f} MB -> {folder}")

    # ---- quantization error, on a sample of charts recomputed now ---------------------------
    rng = np.random.default_rng(0)
    sample = [bids[j] for j in rng.choice(len(bids), size=min(len(bids), max(1, int(len(bids) * args.error_sample))),
                                          replace=False)] if bids else []
    if sample:
        finals = {m: ChartDB(out / mod_kind(m) / MOD_FILE, readonly=True) for m in PACK_MODS}
        diffs, mdiffs = [], []
        for bid in sample:
            _, variants = compute(bid, PACK_MODS)
            for m, p_true in variants.items():
                p_q = finals[m].variant(chart_id_of[bid], m)
                for q in (0.1, 0.5, 0.9):
                    sk = qt.values_at(q)
                    (a_t, m_t), (a_q, m_q) = p_true.expected(sk), p_q.expected(sk)
                    diffs.append(abs(a_t - a_q))
                    mdiffs.append(abs(m_t - m_q))
        for db in finals.values():
            db.close()
        diffs, mdiffs = np.array(diffs), np.array(mdiffs)
        log(f"{args.bits}-bit storage: expected-accuracy error on {len(sample)} charts: "
            f"mean {diffs.mean() * 100:.4f}%, max {diffs.max() * 100:.4f}% (percentage points); "
            f"expected-misses error: mean {mdiffs.mean():.4f}, max {mdiffs.max():.4f} misses")
    for db in (core, *mdbs.values()):
        db.close()
    total = sum(f["size"] for m in manifests.values() for f in m["files"].values())
    log(f"done in {time.time() - t0:.0f}s (this run): {n_charts:,} charts, {len(manifests)} packages, "
        f"{total / 2**20:,.0f} MB -> {out}")
    previous = (work / "report.txt").read_text(encoding="utf-8") if (work / "report.txt").exists() else ""
    (out / "build_report.txt").write_text(previous + "\n".join(report) + "\n", encoding="utf-8")
    shutil.rmtree(work, ignore_errors=True)
    return manifests


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset_dir", required=True, help="dataset folder: meta.json, player_roster.json, player.db")
    ap.add_argument("--congregal_db", required=True)
    ap.add_argument("--plays_db", required=True, help="taiko_plays.sqlite")
    ap.add_argument("--dump_dir", required=True, help="folder with osu_beatmaps.sql and osu_beatmapsets.sql")
    ap.add_argument("--osu_dir", default=None,
                    help="data.ppy.sh osu_files folder (<beatmap_id>.osu), for the chart lengths (required unless "
                         "--no_lengths)")
    ap.add_argument("--no_lengths", action="store_true", help="build without chart lengths (no .osu files)")
    ap.add_argument("--redo_core", action="store_true",
                    help="make the core pack again (e.g. to add the lengths); finished mod packs are kept")
    ap.add_argument("--version", required=True, help="package version, e.g. 2026.11.1")
    ap.add_argument("--out", default=str(C.HERE.parent / "dist" / "base"),
                    help="output folder: one subfolder per package (core, mods_NM, ...)")
    ap.add_argument("--bits", type=int, choices=[8, 16], default=8, help="per-note value precision")
    ap.add_argument("--keypoints", type=int, default=1000)
    ap.add_argument("--tail", type=float, default=0.01, help="fraction used for the tail slopes")
    ap.add_argument("--device", help="cuda / cpu (default: cuda if available)")
    ap.add_argument("--error_sample", type=float, default=0.01, help="fraction of charts used for the error report")
    ap.add_argument("--workers", type=int, default=max(1, min(os.cpu_count() or 1, 8)),
                    help="processes for the star scale's 98%%-hit quantiles (default: CPU count, at most 8)")
    ap.add_argument("--mods_per_pass", type=int, default=12,
                    help="mod combinations of a chart computed in one GPU pass (lower it if the GPU runs out of memory)")
    ap.add_argument("--limit", type=int, help="only the first N charts (testing)")
    ap.add_argument("--overwrite", action="store_true", help="replace finished packages of another build")
    ap.add_argument("--restart", action="store_true", help="discard an unfinished build in <out>/_work")
    build(ap.parse_args(argv))


if __name__ == "__main__":
    main()
