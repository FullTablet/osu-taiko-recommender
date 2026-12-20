"""Everything the GUI needs, without any GUI code (so it can be tested headless)."""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import packages
from . import recommend as R
from .chartdb import ChartDB, IncompatibleDatabase, SplitChartDB
from .mods import mods_label
from .quantiles import QuantileTable
from . import starscale as SS
from .skill import (ImpossiblePlay, PlayData, estimate_skill, judgment_fractions, judgments_from_accuracy,
                    quantiles_for_accuracy, rank_to_quantile)
from .userdata import UserData

COMP_FILE = "complementary.sqlite"

DEFAULT_REC_SETTINGS = {"K": 1000, "S": 10, "priority": None, "target": 0.97, "mods": 0,
                        "acc_min": 0.96, "acc_max": 0.98, "fc_min": None, "fc_max": None,
                        "ss_min": None, "ss_max": None}
RANGE_KEYS = {"acc": ("acc_min", "acc_max"), "fc": ("fc_min", "fc_max"), "ss": ("ss_min", "ss_max")}
RANGE_NAMES = {"acc": "expected accuracy", "fc": "FC probability", "ss": "SS probability"}


def validate_rec_settings(settings: dict) -> dict:
    """Settings for recommend(); raises ValueError with a message for the player. A target
    accuracy and at least one search-range bound are required, and the target must be inside
    the expected-accuracy range (bounds included; a blank bound doesn't limit it)."""
    from .mods import MOD_COMBINATIONS

    settings = dict(settings or {})
    if settings.get("target") is not None and "acc_min" not in settings and "acc_max" not in settings:
        # saved by an older version (no ranges yet): keep its behaviour, target +- 1%
        t = float(settings["target"])
        settings.update(acc_min=round(t - 0.01, 6), acc_max=round(t + 0.01, 6))
    d = dict(DEFAULT_REC_SETTINGS)
    d.update(settings)
    k, s = int(d["K"]), int(d["S"])
    if d.get("target") is None:
        raise ValueError("set a target accuracy (the skill priorities are computed at it)")
    target = float(d["target"])
    pr = d.get("priority")
    mods = int(d["mods"])
    if k < 1 or s < 1:
        raise ValueError("K and S must be at least 1")
    if not 0.0 < target < 1.0:
        raise ValueError("the target accuracy must be above 0% and below 100%")
    if pr is not None and pr not in range(5):
        raise ValueError("unknown skill priority")
    if mods not in MOD_COMBINATIONS:
        raise ValueError("invalid mod combination")
    out = {"K": k, "S": s, "priority": None if pr is None else int(pr), "target": target, "mods": mods}
    for key, (lo_k, hi_k) in RANGE_KEYS.items():
        lo, hi = (None if d.get(x) is None else float(d[x]) for x in (lo_k, hi_k))
        for v in (lo, hi):
            if v is not None and not 0.0 <= v <= 1.0:
                raise ValueError(f"the {RANGE_NAMES[key]} limits must be between 0% and 100%")
        if lo is not None and hi is not None and lo > hi:
            raise ValueError(f"the {RANGE_NAMES[key]} minimum is above its maximum")
        out[lo_k], out[hi_k] = lo, hi
    if all(out[x] is None for pair in RANGE_KEYS.values() for x in pair):
        raise ValueError("set at least one search range: a minimum or maximum expected accuracy, "
                         "FC probability or SS probability")
    lo, hi = out["acc_min"], out["acc_max"]
    eps = 1e-9                                         # the same typed percentage on both sides compares equal
    if (lo is not None and target < lo - eps) or (hi is not None and target > hi + eps):
        span = (f"{lo * 100:.2f}% to {hi * 100:.2f}%" if lo is not None and hi is not None
                else f"at least {lo * 100:.2f}%" if lo is not None else f"at most {hi * 100:.2f}%")
        raise ValueError(f"the target accuracy ({target * 100:.2f}%) must be inside the expected accuracy range "
                         f"({span})")
    return out


def criteria_of(settings: dict) -> dict:
    """{'acc'|'fc'|'ss': (lo, hi)} from validated settings."""
    return {k: (settings[lo], settings[hi]) for k, (lo, hi) in RANGE_KEYS.items()}


@dataclass(frozen=True)
class ChartRef:
    source: str          # 'base' or 'comp'
    chart_id: int


def display_field(info: dict, key: str, unicode: bool = False):
    """info[key], or its Unicode version (artist_unicode, title_unicode) when preferred and present."""
    if unicode and info.get(f"{key}_unicode"):
        return info[f"{key}_unicode"]
    return info.get(key)


def chart_label(info: dict, unicode: bool = False) -> str:
    """'Artist - Title [Version]'; unicode: artist/title in their Unicode spelling when the chart
    has one (only for showing: the text copied for osu!'s search stays ASCII)."""
    return (f"{display_field(info, 'artist', unicode) or '?'} - {display_field(info, 'title', unicode) or '?'} "
            f"[{info.get('version') or '?'}]")


def details_header(info: dict, mods: int, unicode: bool = False) -> str:
    """'Artist - Title [Diff] mapped by Mapper + HDDT' (no '+ ...' for NM)."""
    mapper = f" mapped by {info['creator']}" if info.get("creator") else ""
    return f"{chart_label(info, unicode)}{mapper}" + (f" + {mods_label(mods)}" if mods else "")


class AppState:
    def __init__(self):
        self.user = UserData(packages.user_dir())
        self.base: SplitChartDB | None = None          # ranked charts: core + installed mod packs
        self.quantiles: QuantileTable | None = None
        self.star_scale: SS.StarScale | None = None
        self.star_scale_outdated = False                # the core has a scale file of an older kind
        self.core_manifest: dict | None = None
        self.mod_manifests: dict[int, dict] = {}        # mods -> manifest of each usable mod pack
        self.unusable_mod_packs: dict[str, str] = {}    # kind -> why it can't be used
        self.importer_manifest: dict | None = None
        self.comp: ChartDB | None = None
        self._model = None
        self.reload()

    # ------------------------------------------------------------------ display
    @property
    def prefer_unicode(self) -> bool:
        return bool(self.user.get("prefer_unicode", False))

    def set_prefer_unicode(self, on: bool):
        self.user.set("prefer_unicode", bool(on))

    # ------------------------------------------------------------------ neo ★ scale
    SKILL_DISPLAYS = ("stars", "percentiles")

    @property
    def skill_display(self) -> str:
        """How skills are shown: 'stars' (neo ★, the default) or 'percentiles'. Percentiles
        whenever the core has no star scale (an older core, or a damaged installation)."""
        want = self.user.get("skill_display", "stars")
        if want not in self.SKILL_DISPLAYS:
            want = "stars"
        return want if (want != "stars" or self.star_scale is not None) else "percentiles"

    def set_skill_display(self, mode: str):
        if mode not in self.SKILL_DISPLAYS:
            raise ValueError(f"unknown skill display {mode!r}")
        self.user.set("skill_display", mode)

    def neo_star(self, q):
        """Skill quantile(s) -> neo ★ (None without a star scale)."""
        return None if self.star_scale is None else self.star_scale.neo_star(q)

    def chart_neo_star(self, cm) -> float | None:
        """neo ★ of one chart variant (a recommend.ChartModel): its balanced quantile for hitting
        98% of the notes (starscale.q98) on the star scale."""
        if self.star_scale is None:
            return None
        q = SS.q98(cm)
        return None if not np.isfinite(q) or abs(q) >= SS.Q_LIMIT else float(self.star_scale.neo_star(q))

    def osu_star(self, ref: ChartRef, mods: int) -> float | None:
        """osu!'s star rating of a ranked chart with these mods, visual mods (HD, FL) ignored as
        osu! does; None for imported charts and combinations the dump has no rating for."""
        if ref.source != "base" or self.base is None:
            return None
        return self.base.star_ratings(ref.chart_id).get(SS.osu_star_mods(mods))

    def label(self, info: dict) -> str:
        return chart_label(info or {}, self.prefer_unicode)

    def details_header(self, info: dict, mods: int) -> str:
        return details_header(info or {}, mods, self.prefer_unicode)

    def field(self, info: dict, key: str):
        return display_field(info or {}, key, self.prefer_unicode)

    # ------------------------------------------------------------------ packages
    def reload(self):
        for db in (self.base, self.comp):
            if db is not None:
                db.close()
        self.base = self.comp = self.quantiles = self.star_scale = None
        self.star_scale_outdated = False
        self._model = None
        self.mod_manifests, self.unusable_mod_packs = {}, {}

        def current(kind):
            m = packages.read_manifest(kind)
            return m if m is not None and packages.is_current_format(m) else None   # older layouts: not installed

        self.core_manifest = current(packages.CORE)
        self.importer_manifest = current(packages.IMPORTER)
        if self.core_manifest:
            mod_paths = {}
            for kind, mods in packages.MOD_KINDS.items():
                m = current(kind)
                if m is None:
                    continue
                if m.get("model_id") != self.core_manifest.get("model_id") or m.get("version") != self.core_manifest.get("version"):
                    self.unusable_mod_packs[kind] = (f"version {m.get('version')} doesn't match the core "
                                                     f"({self.core_manifest.get('version')}): download it again")
                    continue
                self.mod_manifests[mods] = m
                mod_paths[mods] = packages.package_dir(kind) / "variants.sqlite"
            d = packages.package_dir(packages.CORE)
            try:
                self.base = SplitChartDB(d / "charts.sqlite", mod_paths)
                self.quantiles = QuantileTable.from_json((d / "skill_quantiles.json").read_text(encoding="utf-8"))
                self.star_scale = SS.StarScale.load(d / SS.FILE)          # optional (None: percentiles only)
                self.star_scale_outdated = self.star_scale is None and (d / SS.FILE).exists()
            except (OSError, ValueError, IncompatibleDatabase):
                if self.base is not None:
                    self.base.close()
                self.base = self.quantiles = self.star_scale = None
                self.core_manifest = None
                self.mod_manifests = {}
        comp_path = packages.user_dir() / COMP_FILE
        if comp_path.exists():
            try:
                self.comp = ChartDB(comp_path, allow_outdated=True)     # an old one can still be recomputed
            except IncompatibleDatabase:
                self.comp = None

    def release_packages(self):
        """Close every file the app holds open inside the package folders, so a new
        package can replace them (Windows can't rename a folder with open files).
        Call reload() afterwards, whether the update worked or not."""
        if self.base is not None:
            self.base.close()
        self.base = self.quantiles = self.star_scale = None
        self._model = None

    @property
    def has_base(self) -> bool:
        return self.base is not None and self.quantiles is not None

    @property
    def base_manifest(self) -> dict | None:              # (old name)
        return self.core_manifest

    @property
    def installed_base_mods(self) -> list[int]:
        """Mod combinations of the ranked charts that are installed and usable."""
        return sorted(self.mod_manifests)

    @property
    def model_id(self) -> str:
        return (self.core_manifest or {}).get("model_id", "")

    @property
    def has_importer(self) -> bool:
        im = self.importer_manifest
        return im is not None and (not self.model_id or im.get("model_id") == self.model_id)

    @property
    def importer_mismatch(self) -> bool:
        im = self.importer_manifest
        return im is not None and bool(self.model_id) and im.get("model_id") != self.model_id

    def installed_version(self, kind: str) -> dict | None:
        """Manifest of an installed package of the current layout (usable or not)."""
        m = packages.read_manifest(kind)
        return m if m is not None and packages.is_current_format(m) else None

    @property
    def comp_valid(self) -> bool:
        """Imported charts are usable only if computed with the installed model (and stored in
        the current format)."""
        return (self.comp is not None and not self.comp.outdated and self.comp.model_id == self.model_id
                and bool(self.model_id))

    def model(self):
        if self._model is None:
            from .importer import ImporterModel

            self._model = ImporterModel(packages.package_dir(packages.IMPORTER) / "note_net.npz")
        return self._model

    def ensure_comp(self) -> ChartDB:
        if self.comp is None:
            mid = self.model_id or (self.importer_manifest or {}).get("model_id", "")
            self.comp = ChartDB(packages.user_dir() / COMP_FILE,
                                create_meta={"kind": "complementary", "model_id": mid, "bits": 16})
        return self.comp

    # ------------------------------------------------------------------ charts
    def db(self, source: str) -> ChartDB | None:
        return self.base if source == "base" else (self.comp if self.comp_valid else None)

    def chart_info(self, ref: ChartRef) -> dict | None:
        db = self.db(ref.source)
        return db.chart(ref.chart_id) if db else None

    def variant(self, ref: ChartRef, mods: int):
        db = self.db(ref.source)
        return db.variant(ref.chart_id, mods) if db else None

    def note_count(self, ref: ChartRef) -> int | None:
        """Notes (hit circles) of the chart: what accuracy and misses are counted over."""
        info = self.chart_info(ref)
        if info and info.get("n_notes"):
            return int(info["n_notes"])
        db = self.db(ref.source)
        mods = db.mods_of(ref.chart_id) if db else []
        v = self.variant(ref, mods[0]) if mods else None
        return len(v) if v is not None else None

    def check_play(self, ref: ChartRef, accuracy: float, misses: int) -> tuple[int, int, int]:
        """(great, ok, miss) of a play with this accuracy (0..1) and miss count on the chart;
        raises skill.ImpossiblePlay (with a message for the player) if no play can have them."""
        n = self.note_count(ref)
        if not n:
            raise ImpossiblePlay("the chart's note count is unknown")
        return judgments_from_accuracy(accuracy, misses, n)

    def resolve_play(self, play: dict) -> ChartRef | None:
        if play["source"] == "base" and self.base is not None:
            ids = self.base.find(beatmap_id=play["beatmap_id"])
        elif play["source"] == "comp" and self.comp_valid:
            ids = self.comp.find(file_md5=play["file_md5"])
        else:
            ids = []
        return ChartRef(play["source"], ids[0]) if ids else None

    def search(self, text: str, limit: int = 300) -> list[tuple[ChartRef, dict]]:
        """Base charts are searched by beatmap ID (or words); imported charts by file hash (or words)."""
        out = []
        if self.base is not None:
            out += [(ChartRef("base", r["chart_id"]), r) for r in self.base.search(text, limit)]
        if self.comp_valid:
            out += [(ChartRef("comp", r["chart_id"]), r) for r in self.comp.search(text, limit)]
        return out

    # ------------------------------------------------------------------ skill
    def current_skill(self) -> dict | None:
        cur = self.user.current_skill()
        if cur is None or not self.has_base:
            return cur
        cur["quantiles"] = self.quantiles.quantiles_of(cur["skill"])        # always w.r.t. the installed table
        # change since the previous estimate (both measured with the installed table; only if
        # both raw skills come from the same model, otherwise they aren't comparable)
        prev = self.user.previous_skill()
        cur["change"] = None
        if prev is not None and (prev.get("model_id") or "") == (cur.get("model_id") or ""):
            cur["change"] = cur["quantiles"] - self.quantiles.quantiles_of(prev["skill"])
        return cur

    def set_skill_from_rank(self, rank: int) -> np.ndarray:
        q = rank_to_quantile(rank)
        skill = self.quantiles.values_at(q)
        self.user.save_skill(skill, self.quantiles.quantiles_of(skill), 0, "rank", self.model_id)
        self.user.set("pp_rank", int(rank))
        return skill

    def play_data(self, max_plays: int = 1000, progress=None) -> tuple[list[PlayData], dict]:
        """The most recent plays WITH a miss count (oldest first; at most max_plays) with
        their per-note values and judgment fractions. Returns (data, skipped) where skipped
        counts the plays left out: 'no_misses' (entered before miss counts existed),
        'missing' (chart or mod combination not available), 'impossible' (accuracy and
        misses don't fit the chart)."""
        plays = [p for p in self.user.plays() if p.get("misses") is not None][-max_plays:]
        skipped = dict(no_misses=self.user.count_plays_without_misses(), missing=0, impossible=0)
        data = []
        for i, p in enumerate(plays):
            ref = self.resolve_play(p)
            v = self.variant(ref, p["mods"]) if ref else None
            if v is None or not len(v):
                skipped["missing"] += 1
            else:
                try:
                    data.append(PlayData(v, judgment_fractions(p["accuracy"], p["misses"], len(v))))
                except ImpossiblePlay:
                    skipped["impossible"] += 1
            if progress and (i % 20 == 0 or i + 1 == len(plays)):
                progress(0.8 * (i + 1) / max(len(plays), 1), f"loading plays {i + 1}/{len(plays)}")
        return data, skipped

    def update_skill(self, progress=None) -> dict:
        cur = self.user.current_skill()
        if cur is None:
            raise RuntimeError("no starting skill: enter your pp rank first")
        data, skipped = self.play_data(progress=progress)
        if progress:
            progress(0.85, "estimating skill")
        skill, info = estimate_skill(data, prior_mean=cur["skill"], quantile_table=self.quantiles,
                                     progress=(lambda f: progress(0.85 + 0.15 * f, "estimating skill")) if progress else None)
        q = self.quantiles.quantiles_of(skill)
        self.user.save_skill(skill, q, len(data), "plays", self.model_id)
        info.update(skipped, skill=skill, quantiles=q)
        return info

    def expected(self, ref: ChartRef, mods: int, skill=None) -> tuple[float, float] | None:
        """(expected accuracy 0..1, expected misses) with the current (or given) skill."""
        v = self.variant(ref, mods)
        if v is None:
            return None
        s = self.current_skill()["skill"] if skill is None else skill
        return v.expected(s)

    def expected_accuracy(self, ref: ChartRef, mods: int, skill=None) -> float | None:
        e = self.expected(ref, mods, skill)
        return None if e is None else e[0]

    def quantiles_needed(self, ref: ChartRef, mods: int, direction, target: float):
        v = self.variant(ref, mods)
        if v is None:
            return None
        return quantiles_for_accuracy(v, self.quantiles, direction, target)

    # ------------------------------------------------------------------ recommendations
    def recommendation_settings(self) -> dict:
        saved = dict(self.user.get("recommendation", {}) or {})
        try:
            return validate_rec_settings(saved)
        except (ValueError, TypeError):
            d = dict(DEFAULT_REC_SETTINGS)
            d.update({k: v for k, v in saved.items() if k in ("K", "S", "priority", "mods")})
            return d

    def save_recommendation_settings(self, settings: dict):
        clean = validate_rec_settings(settings)
        self.user.set("recommendation", clean)
        return clean

    def count_variants(self, mods: int) -> int:
        return sum(db.count_variants(mods) for _, db in self._pools())

    def _pools(self):
        pools = []
        if self.base is not None:
            pools.append(("base", self.base))
        if self.comp_valid:
            pools.append(("comp", self.comp))
        return pools

    def random_variants(self, k: int, mods: int, rng=random) -> list[ChartRef]:
        """k random charts (without repetition) that have the given mod combination,
        drawn uniformly from the base and imported charts together."""
        pools = self._pools()
        counts = [db.count_variants(mods) for _, db in pools]
        total = sum(counts)
        picks = rng.sample(range(total), min(k, total)) if total else []
        out, start = [], 0
        for (src, db), c in zip(pools, counts):
            kk = sum(1 for i in picks if start <= i < start + c)
            start += c
            if kk:
                out += [ChartRef(src, cid) for cid in db.random_chart_ids(mods, kk)]
        rng.shuffle(out)
        return out

    def recommend(self, settings: dict | None = None, progress=None, cancelled=lambda: False) -> dict:
        """Draw K random charts with the selected mods, compute each fit error, return the S
        lowest (see recommend.py), with the priority of every skill dimension for those S."""
        st = validate_rec_settings(settings or self.recommendation_settings())
        target, mods, pdim = st["target"], st["mods"], st["priority"]
        crit = criteria_of(st)
        skill = self.current_skill()["skill"]
        cands = self.random_variants(st["K"], mods)
        scored = []
        for i, ref in enumerate(cands):
            if cancelled():
                break
            v = self.variant(ref, mods)
            if v is not None and len(v):
                cm = R.ChartModel(v, self.quantiles)
                ev = R.evaluate(cm, skill, target, pdim, crit)
                scored.append((ev["fiterror"], ref, cm, ev))
            if progress and (i % 5 == 0 or i + 1 == len(cands)):
                progress(0.9 * (i + 1) / max(len(cands), 1), f"checking chart {i + 1:,}/{len(cands):,}")
        scored.sort(key=lambda t: t[0])
        chosen = scored[:st["S"]]
        out = []
        for j, (fit, ref, cm, ev) in enumerate(chosen):
            out.append(self._rec_row(ref, mods, target, cm, ev))
            if progress:
                progress(0.9 + 0.1 * (j + 1) / max(len(chosen), 1), "computing skill priorities")
        return dict(charts=out, candidates=len(scored), in_window=sum(1 for s in scored if s[3]["in_window"]),
                    settings=st, available=self.count_variants(mods))

    def chart_details(self, ref: ChartRef, mods: int, target: float, progress=None, criteria: dict | None = None) -> dict:
        """Everything the chart details window shows: the header, the per-note expected
        accuracy and miss chance (current skill, these mods) and, for every mod combination
        the chart has in the database, the expected accuracy and misses and the priority of
        each skill at `target`, plus the FC and SS probabilities; in_range: for each search range
        used (criteria, default target +- 1%), whether the value is inside it."""
        criteria = R.default_criteria(target) if criteria is None else criteria
        info = self.chart_info(ref) or {}
        skill = self.current_skill()["skill"]
        v = self.variant(ref, mods)
        per_note, per_note_miss = v.per_note(skill) if v is not None else (np.zeros(0), np.zeros(0))
        rows = []
        all_mods = list(self.db(ref.source).mods_of(ref.chart_id))
        for i, m in enumerate(all_mods):
            vm = self.variant(ref, m)
            if vm is None or not len(vm):
                continue
            cm = R.ChartModel(vm, self.quantiles)
            acc_j, miss_j = cm.params.per_note(skill)
            st = cm.stats_at_skill(skill)
            _, inside = R.check_ranges({"acc": st["accuracy"], "fc": st["fc"], "ss": st["ss"]}, criteria)
            rows.append(dict(mods=m, mods_label=mods_label(m), star=self.osu_star(ref, m),
                             neo_star=self.chart_neo_star(cm), expected=float(acc_j.mean()),
                             expected_misses=float(miss_j.sum()), fc=st["fc"], ss=st["ss"], in_range=inside,
                             priorities=R.all_priorities(cm, target),
                             per_note=acc_j, per_note_miss=miss_j, header=self.details_header(info, m)))
            if progress:
                progress((i + 1) / len(all_mods), f"{mods_label(m)} ({i + 1}/{len(all_mods)})")
        return dict(ref=ref, mods=mods, info=info, target=target, per_note=per_note, per_note_miss=per_note_miss,
                    rows=rows, header=self.details_header(info, mods), criteria=criteria)

    def _rec_row(self, ref: ChartRef, mods: int, target: float, cm, ev) -> dict:
        pri = R.all_priorities(cm, target, ev["priorities"], ev["x_c"])
        info = self.chart_info(ref)
        return dict(ref=ref, mods=mods, expected=ev["ha"], expected_misses=ev["misses"], fc=ev["fc"], ss=ev["ss"],
                    in_range=ev["in_range"], hapower=ev["hapower"], fiterror=ev["fiterror"], n_notes=cm.n,
                    in_window=ev["in_window"], priorities=pri, info=info, label=self.label(info),
                    mods_label=mods_label(mods), star=self.osu_star(ref, mods), neo_star=self.chart_neo_star(cm))

    def recommendation_row(self, ref: ChartRef, settings: dict | None = None) -> dict | None:
        """A row like recommend()'s for a chart the player picked by hand (with the mods and
        target of the settings); None if the chart lacks that mod combination."""
        st = validate_rec_settings(settings or self.recommendation_settings())
        v = self.variant(ref, st["mods"])
        if v is None or not len(v):
            return None
        cm = R.ChartModel(v, self.quantiles)
        ev = R.evaluate(cm, self.current_skill()["skill"], st["target"], st["priority"], criteria_of(st))
        return self._rec_row(ref, st["mods"], st["target"], cm, ev)

    def record_plays(self, rows: list[tuple]):
        """rows (ref, mods, accuracy 0..1, misses) in play order (the last becomes the most
        recent). Every row is checked first (skill.ImpossiblePlay names the first bad one);
        nothing is recorded unless all are possible."""
        for i, (ref, mods, acc, misses) in enumerate(rows):
            try:
                self.check_play(ref, acc, misses)
            except ImpossiblePlay as e:
                raise ImpossiblePlay(f"{self.label(self.chart_info(ref) or {})}: {e}", e.nearest) from None
        for ref, mods, acc, misses in rows:
            info = self.chart_info(ref)
            if ref.source == "base":
                self.user.add_play("base", mods, acc, beatmap_id=info["beatmap_id"], label=chart_label(info),
                                   misses=misses)
            else:
                self.user.add_play("comp", mods, acc, file_md5=info["file_md5"], label=chart_label(info),
                                   misses=misses)

    def close(self):
        for db in (self.base, self.comp):
            if db is not None:
                db.close()
        self.user.close()


def default_rank_prompt_needed(state: AppState) -> bool:
    return state.has_base and state.user.current_skill() is None


def file_size_text(path: Path) -> str:
    try:
        return f"{path.stat().st_size / 2**20:,.1f} MB"
    except OSError:
        return "-"
