"""Chart databases (SQLite): the ranked charts (core + mod packs) and the user's
complementary (imported) charts share one format.

Per chart: metadata. Per (chart, mods) "variant": the note subnet's 12 per-note
values (format 2, great/ok/miss model): slope_a (5), slope_b (5), bias_a, bias_b
(see skill.py), stored compactly:
  * each of the 12 columns is quantized to `bits` (8 or 16) bits between its own
    min and max for that variant (stored as float32 lo/step),
  * stored column-major (all slope_a_1 values, then slope_a_2, ...) and zlib-compressed.
With 8 bits the error per value is at most (max-min)/510; build_base_package.py
reports its effect on expected accuracies and misses.

Format 1 (the old accuracy-only model: slope (5) + bias (5)) can't be read. An imported
(complementary) database in format 1 still opens with allow_outdated=True, so its charts
can be recomputed from their stored .osu files with the new model (importer.recompute_all
upgrades it); until then it has no usable variants.

Imported charts also keep their zlib-compressed .osu file, so they can be
recomputed when a new model is installed.

The ranked charts come split in packages (see packages.py): the core pack's charts.sqlite
has the charts and no variants; each mod pack's variants.sqlite has one mod combination's
variants and no charts. SplitChartDB puts them together behind the same interface.
"""
from __future__ import annotations

import sqlite3
import time
import zlib
from pathlib import Path

import numpy as np

from .skill import NoteParams

FORMAT_NAME = "taiko-chart-db"
FORMAT_VERSION = 2
N_VALUES = 12                     # slope_a (5) + slope_b (5) + bias_a + bias_b

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS charts (
    chart_id        INTEGER PRIMARY KEY,
    beatmap_id      INTEGER,
    beatmapset_id   INTEGER,
    file_md5        TEXT,
    artist          TEXT,
    title           TEXT,
    artist_unicode  TEXT,
    title_unicode   TEXT,
    creator         TEXT,
    version         TEXT,
    source          TEXT,
    tags            TEXT,
    status          INTEGER,          -- osu! approved value (1 ranked, 2 approved, ...); NULL if unknown
    length_s        REAL,
    bpm             REAL,
    od              REAL,
    hp              REAL,
    n_notes         INTEGER,
    file_name       TEXT,
    added_at        TEXT,
    osu_blob        BLOB              -- zlib .osu (imported charts only)
);
CREATE INDEX IF NOT EXISTS idx_charts_bid ON charts(beatmap_id);
CREATE INDEX IF NOT EXISTS idx_charts_md5 ON charts(file_md5);
CREATE TABLE IF NOT EXISTS variants (
    chart_id  INTEGER NOT NULL,
    mods      INTEGER NOT NULL,
    n_notes   INTEGER NOT NULL,
    lo        BLOB NOT NULL,          -- float32 x 12
    step      BLOB NOT NULL,          -- float32 x 12
    data      BLOB NOT NULL,          -- zlib(uint8/uint16 12 x n, column-major)
    PRIMARY KEY (chart_id, mods)
);
CREATE TABLE IF NOT EXISTS star_ratings (     -- osu!'s own star rating (ranked charts; 2026-12-03)
    chart_id    INTEGER NOT NULL,
    mods        INTEGER NOT NULL,             -- osu!'s difficulty bitmask (EZ 2, HR 16, DT 64, HT 256, ...)
    star_rating REAL NOT NULL,
    PRIMARY KEY (chart_id, mods)
);
"""

CHART_COLUMNS = ["beatmap_id", "beatmapset_id", "file_md5", "artist", "title", "artist_unicode",
                 "title_unicode", "creator", "version", "source", "tags", "status", "length_s", "bpm",
                 "od", "hp", "n_notes", "file_name", "added_at"]


class IncompatibleDatabase(Exception):
    pass


def encode_values(params: NoteParams, bits: int = 8) -> tuple[bytes, bytes, bytes]:
    x = np.concatenate([np.asarray(params.slope_a, np.float32), np.asarray(params.slope_b, np.float32),
                        np.asarray(params.bias_a, np.float32).reshape(-1, 1),
                        np.asarray(params.bias_b, np.float32).reshape(-1, 1)], axis=1)          # (n, 12)
    if x.shape[1] != N_VALUES:
        raise ValueError("slope_a and slope_b must be (n, 5), bias_a and bias_b (n,)")
    levels = (1 << bits) - 1
    lo = x.min(axis=0) if len(x) else np.zeros(N_VALUES, np.float32)
    hi = x.max(axis=0) if len(x) else np.zeros(N_VALUES, np.float32)
    step = np.where(hi > lo, (hi - lo) / levels, 1.0).astype(np.float32)
    q = np.rint((x - lo) / step).clip(0, levels).astype(np.uint8 if bits == 8 else np.uint16)
    data = zlib.compress(np.ascontiguousarray(q.T).tobytes(), 9)
    return lo.astype(np.float32).tobytes(), step.tobytes(), data


def decode_values(n: int, lo: bytes, step: bytes, data: bytes, bits: int) -> NoteParams:
    dtype = np.uint8 if bits == 8 else np.uint16
    q = np.frombuffer(zlib.decompress(data), dtype).reshape(N_VALUES, n).T
    x = q.astype(np.float32) * np.frombuffer(step, np.float32) + np.frombuffer(lo, np.float32)
    return NoteParams(x[:, :5], x[:, 5:10], x[:, 10].copy(), x[:, 11].copy())


class ChartDB:
    """One chart database file."""

    def __init__(self, path, create_meta: dict | None = None, readonly: bool = False,
                 allow_outdated: bool = False):
        self.path = Path(path)
        if readonly:
            if not self.path.exists():
                raise FileNotFoundError(self.path)
            self.conn = sqlite3.connect(f"file:{self.path.as_posix()}?mode=ro", uri=True, check_same_thread=False)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(self.path, check_same_thread=False)
            self.conn.executescript(SCHEMA)
        self.readonly = readonly
        meta = self.meta()
        if not meta:
            if create_meta is None:
                raise IncompatibleDatabase(f"{self.path} is not a chart database")
            m = {"format": FORMAT_NAME, "format_version": str(FORMAT_VERSION), "bits": "8",
                 "created": time.strftime("%Y-%m-%d %H:%M:%S")}
            m.update({k: str(v) for k, v in create_meta.items()})
            self.conn.executemany("INSERT INTO meta VALUES (?,?)", m.items())
            self.conn.commit()
            meta = m
        version = int(meta.get("format_version", 0))
        if meta.get("format") != FORMAT_NAME or version > FORMAT_VERSION:
            raise IncompatibleDatabase(f"{self.path}: unsupported chart database format")
        self.outdated = version < FORMAT_VERSION
        self.upgrading = False                    # set by importer.recompute_all
        if self.outdated and not allow_outdated:
            raise IncompatibleDatabase(f"{self.path}: made for an older model (chart database format {version})")
        self.bits = int(meta.get("bits", 8))

    def close(self):
        self.conn.close()

    # ------------------------------------------------------------------ meta
    def meta(self) -> dict:
        try:
            return dict(self.conn.execute("SELECT key, value FROM meta"))
        except sqlite3.OperationalError:
            return {}

    def set_meta(self, **kv):
        self.conn.executemany("INSERT OR REPLACE INTO meta VALUES (?,?)", [(k, str(v)) for k, v in kv.items()])
        self.conn.commit()

    @property
    def model_id(self) -> str:
        return self.meta().get("model_id", "")

    # ------------------------------------------------------------------ write
    def add_chart(self, info: dict, variants: dict[int, NoteParams],
                  osu_bytes: bytes | None = None, commit: bool = True, chart_id: int | None = None) -> int:
        """chart_id: a fixed id (replacing any chart with it; the builder uses this so an
        interrupted build can be resumed); default: the next free id."""
        row = [info.get(c) for c in CHART_COLUMNS]
        if row[CHART_COLUMNS.index("added_at")] is None:
            row[CHART_COLUMNS.index("added_at")] = time.strftime("%Y-%m-%d %H:%M:%S")
        cols = CHART_COLUMNS + ["osu_blob"]
        vals = row + [zlib.compress(osu_bytes, 9) if osu_bytes else None]
        verb = "INSERT"
        if chart_id is not None:
            cols, vals, verb = ["chart_id"] + cols, [int(chart_id)] + vals, "INSERT OR REPLACE"
        cur = self.conn.execute(f"{verb} INTO charts ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", vals)
        cid = cur.lastrowid if chart_id is None else int(chart_id)
        self.put_variants(cid, variants, commit=False)
        if commit:
            self.conn.commit()
        return cid

    def put_variants(self, chart_id: int, variants: dict, commit: bool = True):
        rows = []
        if self.outdated and not self.upgrading:
            raise IncompatibleDatabase(f"{self.path}: recompute it before adding new values")
        for mods, params in variants.items():
            lo, step, data = encode_values(params, self.bits)
            rows.append((chart_id, int(mods), len(params), lo, step, data))
        self.conn.executemany("INSERT OR REPLACE INTO variants VALUES (?,?,?,?,?,?)", rows)
        if commit:
            self.conn.commit()

    def delete_variants(self, chart_id: int, mods_list, commit: bool = True):
        self.conn.executemany("DELETE FROM variants WHERE chart_id = ? AND mods = ?",
                              [(int(chart_id), int(m)) for m in mods_list])
        if commit:
            self.conn.commit()

    def put_star_ratings(self, rows, commit: bool = True):
        """rows: (chart_id, mods, star_rating)."""
        self.conn.executemany("INSERT OR REPLACE INTO star_ratings VALUES (?,?,?)",
                              [(int(c), int(m), float(v)) for c, m, v in rows])
        if commit:
            self.conn.commit()

    def star_ratings(self, chart_id: int) -> dict[int, float]:
        """{mods: osu! star rating} of a ranked chart, as osu!'s difficulty table has them (not
        every mod combination is there; empty for imported charts and older databases)."""
        try:
            return {int(m): float(v) for m, v in self.conn.execute(
                "SELECT mods, star_rating FROM star_ratings WHERE chart_id = ?", (int(chart_id),))}
        except sqlite3.OperationalError:                     # a database from before the table existed
            return {}

    def delete_charts(self, chart_ids):
        ids = [(int(c),) for c in chart_ids]
        if self._has_table("star_ratings"):
            self.conn.executemany("DELETE FROM star_ratings WHERE chart_id = ?", ids)
        self.conn.executemany("DELETE FROM variants WHERE chart_id = ?", ids)
        self.conn.executemany("DELETE FROM charts WHERE chart_id = ?", ids)
        self.conn.commit()

    def _has_table(self, name: str) -> bool:
        return self.conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)).fetchone() \
            is not None

    def commit(self):
        self.conn.commit()

    # ------------------------------------------------------------------ read
    def variant(self, chart_id: int, mods: int) -> NoteParams | None:
        if self.outdated:
            return None
        row = self.conn.execute("SELECT n_notes, lo, step, data FROM variants WHERE chart_id = ? AND mods = ?",
                                (int(chart_id), int(mods))).fetchone()
        if row is None:
            return None
        return decode_values(row[0], row[1], row[2], row[3], self.bits)

    def mods_of(self, chart_id: int) -> list[int]:
        return [r[0] for r in self.conn.execute("SELECT mods FROM variants WHERE chart_id = ? ORDER BY mods",
                                                (int(chart_id),))]

    def chart(self, chart_id: int) -> dict | None:
        cur = self.conn.execute(f"SELECT chart_id, {', '.join(CHART_COLUMNS)} FROM charts WHERE chart_id = ?",
                                (int(chart_id),))
        row = cur.fetchone()
        return None if row is None else dict(zip(["chart_id"] + CHART_COLUMNS, row))

    def osu_bytes(self, chart_id: int) -> bytes | None:
        row = self.conn.execute("SELECT osu_blob FROM charts WHERE chart_id = ?", (int(chart_id),)).fetchone()
        return zlib.decompress(row[0]) if row and row[0] else None

    def find(self, beatmap_id: int | None = None, file_md5: str | None = None) -> list[int]:
        if beatmap_id is not None:
            return [r[0] for r in self.conn.execute("SELECT chart_id FROM charts WHERE beatmap_id = ?", (int(beatmap_id),))]
        if file_md5 is not None:
            return [r[0] for r in self.conn.execute("SELECT chart_id FROM charts WHERE file_md5 = ?", (file_md5.lower(),))]
        return []

    def search(self, text: str = "", limit: int = 500) -> list[dict]:
        """Charts whose artist/title/version/creator contain `text` (all words), or whose
        beatmap ID / file hash equals it."""
        cols = ["chart_id"] + CHART_COLUMNS
        sel = f"SELECT {', '.join(cols)} FROM charts"
        text = text.strip()
        if not text:
            rows = self.conn.execute(sel + " ORDER BY chart_id DESC LIMIT ?", (limit,)).fetchall()
        elif text.isdigit():
            rows = self.conn.execute(sel + " WHERE beatmap_id = ? OR beatmapset_id = ? LIMIT ?",
                                     (int(text), int(text), limit)).fetchall()
        elif len(text) == 32 and all(ch in "0123456789abcdefABCDEF" for ch in text):
            rows = self.conn.execute(sel + " WHERE file_md5 = ? LIMIT ?", (text.lower(), limit)).fetchall()
        else:
            words = text.lower().split()
            cond = " AND ".join(["lower(coalesce(artist,'') || ' ' || coalesce(title,'') || ' ' || "
                                 "coalesce(version,'') || ' ' || coalesce(creator,'')) LIKE ?"] * len(words))
            rows = self.conn.execute(sel + f" WHERE {cond} LIMIT ?", [f"%{w}%" for w in words] + [limit]).fetchall()
        return [dict(zip(cols, r)) for r in rows]

    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM charts").fetchone()[0]

    def finish_upgrade(self):
        """Called by importer.recompute_all once EVERY chart has new values: from now on the
        database is in the current format. (Until then it stays outdated, so a cancelled
        recomputation is simply started over next time.)"""
        self.set_meta(format_version=FORMAT_VERSION)
        self.outdated = False

    def has_variant(self, chart_id: int, mods: int) -> bool:
        if self.outdated:
            return False
        return self.conn.execute("SELECT 1 FROM variants WHERE chart_id = ? AND mods = ?",
                                 (int(chart_id), int(mods))).fetchone() is not None

    def count_variants(self, mods: int) -> int:
        if self.outdated:
            return 0
        return self.conn.execute("SELECT COUNT(*) FROM variants WHERE mods = ?", (int(mods),)).fetchone()[0]

    def random_chart_ids(self, mods: int, k: int) -> list[int]:
        if self.outdated or k <= 0:
            return []
        return [r[0] for r in self.conn.execute(
            "SELECT chart_id FROM variants WHERE mods = ? ORDER BY RANDOM() LIMIT ?", (int(mods), int(k)))]

    def chart_ids(self) -> set[int]:
        return {r[0] for r in self.conn.execute("SELECT chart_id FROM charts")}

    def variant_chart_ids(self, mods: int) -> set[int]:
        return {r[0] for r in self.conn.execute("SELECT chart_id FROM variants WHERE mods = ?", (int(mods),))}

    def all_variants(self) -> list[tuple[int, int]]:
        return self.conn.execute("SELECT chart_id, mods FROM variants").fetchall()

    def md5_set(self) -> set:
        return {r[0] for r in self.conn.execute("SELECT file_md5 FROM charts WHERE file_md5 IS NOT NULL")}

    # ------------------------------------------------------------------ merge
    def merge_from(self, other_path, progress=None) -> tuple[int, int]:
        """Append the charts of another complementary database, skipping file hashes
        already present. Raises IncompatibleDatabase if the model differs."""
        other = ChartDB(other_path, readonly=True, allow_outdated=True)
        try:
            if other.outdated:
                raise IncompatibleDatabase("that database was made for an older version of the model")
            if other.model_id != self.model_id:
                raise IncompatibleDatabase(
                    f"that database was made with model {other.model_id or '?'}; yours uses {self.model_id or '?'}")
            have = self.md5_set()
            ids = [r[0] for r in other.conn.execute("SELECT chart_id FROM charts ORDER BY chart_id")]
            added = skipped = 0
            for i, cid in enumerate(ids):
                info = other.chart(cid)
                if info["file_md5"] in have:
                    skipped += 1
                    continue
                osu = other.osu_bytes(cid)
                variants = {m: other.variant(cid, m) for m in other.mods_of(cid)}
                self.add_chart(info, variants, osu, commit=False)
                have.add(info["file_md5"])
                added += 1
                if progress:
                    progress((i + 1) / len(ids))
            self.conn.commit()
            return added, skipped
        finally:
            other.close()


class SplitChartDB:
    """The ranked charts: the core pack's charts.sqlite (chart list + metadata) plus one
    variants.sqlite per installed mod pack. Offers the reading methods of ChartDB that the
    app uses; only installed mod combinations exist."""

    def __init__(self, core_path, mod_paths: dict[int, Path]):
        self.core = ChartDB(core_path, readonly=True)
        self.mods: dict[int, ChartDB] = {}
        try:
            for m, path in sorted(mod_paths.items()):
                self.mods[int(m)] = ChartDB(path, readonly=True)
        except Exception:
            self.close()
            raise
        self.path = self.core.path
        self.outdated = False

    @property
    def model_id(self) -> str:
        return self.core.model_id

    def meta(self) -> dict:
        return self.core.meta()

    def installed_mods(self) -> list[int]:
        return sorted(self.mods)

    def chart(self, chart_id: int):
        return self.core.chart(chart_id)

    def find(self, **kw):
        return self.core.find(**kw)

    def search(self, text: str = "", limit: int = 500):
        return self.core.search(text, limit)

    def count(self) -> int:
        return self.core.count()

    def star_ratings(self, chart_id: int) -> dict[int, float]:
        return self.core.star_ratings(chart_id)

    def osu_bytes(self, chart_id: int):
        return None

    def variant(self, chart_id: int, mods: int):
        db = self.mods.get(int(mods))
        return db.variant(chart_id, mods) if db is not None else None

    def has_variant(self, chart_id: int, mods: int) -> bool:
        db = self.mods.get(int(mods))
        return db is not None and db.has_variant(chart_id, mods)

    def mods_of(self, chart_id: int) -> list[int]:
        return [m for m, db in sorted(self.mods.items()) if db.has_variant(chart_id, m)]

    def count_variants(self, mods: int) -> int:
        db = self.mods.get(int(mods))
        return db.count_variants(mods) if db is not None else 0

    def random_chart_ids(self, mods: int, k: int) -> list[int]:
        db = self.mods.get(int(mods))
        return db.random_chart_ids(mods, k) if db is not None else []

    def close(self):
        for db in [getattr(self, "core", None), *getattr(self, "mods", {}).values()]:
            if db is not None:
                db.close()
