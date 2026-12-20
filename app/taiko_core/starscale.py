"""The "neo ★" scale: skill quantile <-> a star-rating-like value (decisions of 2026-12-04 and
2026-12-10).

Built by the app builder (build_base_package.py) and shipped in the core pack as
star_scale.json:

  * for every ranked chart and mod combination WITHOUT visual mods (HD, FL) that has an osu!
    star rating, the balanced skill quantile q98 at which the player is expected to hit 98% of
    the notes, i.e. miss 2% of them (every skill dimension at the same quantile,
    recommend.hitpower; only the model's hit/miss part counts, the great/ok split doesn't).
    Until 2026-12-10 it was the quantile for 98% expected accuracy (recommend.hapower); scale
    files built that way are rejected by load() (see BASIS), so the app shows percentiles until
    the core pack is rebuilt;
  * the list of q98 values and the list of their star ratings are sorted independently
    (each chart and mod combination counted once) and paired by rank: the skill level at
    rank r among the charts maps to the star rating at rank r (an equipercentile mapping,
    increasing by construction);
  * stored as a QuantileTable with two "dimensions" over the same 1,000 rank keypoints:
    dimension 0 = q98, dimension 1 = star rating, with the same linear interpolation between
    keypoints and linear tail extrapolation (secant over the outer 1%) as skill_quantiles.json.

Conversions (both directions go through the rank, so they are exact inverses):
    neo_star(q)   = table.value(1, table.quantile(0, q))
    quantile(s)   = table.value(0, table.quantile(1, s))

Meaning: a chart's neo ★ is neo_star(q98 of that chart): the model's estimate of how hard it
is to hit 98% of the notes (miss at most 2%) for a player with a balanced skill set, on the
familiar star scale. A skill dimension at quantile q shown in neo ★ is neo_star(q): a balanced
player at that level would miss about 2% of the notes on charts of about that neo ★.
Visual mods are left out of the table because osu!'s star rating ignores them while the model
doesn't (HDDT would pair DT's star rating with a harder q98); neo ★ itself is computed for every
combination, visual mods and imported charts included.
"""
from __future__ import annotations

import numpy as np

from .quantiles import QuantileTable

TARGET = 0.98                          # expected share of notes hit (not missed) the scale is defined at
BASIS = "hit_rate"                     # meta "basis"; files without it (the 98%-accuracy scale) are rejected
FILE = "star_scale.json"
VISUAL_MODS = 8 | 1024                 # HD, FL: not part of osu!'s star rating
Q_LIMIT = 1e3                          # q98 beyond this = the root wasn't bracketed: left out


def osu_star_mods(mods: int) -> int:
    """The mod combination osu!'s star rating is looked up for: visual mods dropped."""
    return int(mods) & ~VISUAL_MODS


class StarScale:
    def __init__(self, table: QuantileTable):
        if table.D != 2:
            raise ValueError("a star scale table has two rows (q98, star rating)")
        if table.meta.get("basis") != BASIS or table.meta.get("target_hit_rate") != TARGET:
            raise ValueError(f"not a {TARGET:.0%}-hit-rate star scale (an older scale file?)")
        self.table = table
        self.meta = table.meta

    @classmethod
    def from_pairs(cls, q98, stars, keypoints: int = 1000, tail: float = 0.01, meta: dict | None = None) -> "StarScale":
        """Equipercentile table from the q98 values and the star ratings (sorted independently)."""
        q98 = np.asarray(q98, np.float64)
        stars = np.asarray(stars, np.float64)
        if q98.shape != stars.shape or q98.ndim != 1 or len(q98) < 2:
            raise ValueError("need at least two (q98, star rating) pairs")
        t = QuantileTable.from_samples(np.stack([q98, stars], 1), keypoints=keypoints, tail=tail)
        t.meta.update({"basis": BASIS, "target_hit_rate": TARGET, "kind": "star_scale"}, **(meta or {}))
        return cls(t)

    def to_json(self) -> str:
        return self.table.to_json()

    @classmethod
    def from_json(cls, text: str) -> "StarScale":
        return cls(QuantileTable.from_json(text))

    @classmethod
    def load(cls, path) -> "StarScale | None":
        """The scale in this file, or None if it's missing, damaged or of an older kind."""
        try:
            with open(path, encoding="utf-8") as f:
                return cls.from_json(f.read())
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def neo_star(self, q):
        """Skill quantile (scalar or array) -> neo ★."""
        return self.table.value(1, self.table.quantile(0, q))

    def quantile(self, star):
        """neo ★ (scalar or array) -> skill quantile."""
        return self.table.value(0, self.table.quantile(1, star))


def q98(cm) -> float:
    """Balanced skill quantile at which a chart variant (a recommend.ChartModel) is expected to be
    hit on TARGET of its notes."""
    from .recommend import hitpower

    return hitpower(cm, TARGET)


def chart_q98(params, skill_table) -> float:
    """q98 of a chart variant given by its note parameters (skill.NoteParams)."""
    from .recommend import ChartModel

    return q98(ChartModel(params, skill_table))


def neo_star_of(params, skill_table, scale: StarScale | None) -> float | None:
    if scale is None or params is None or len(params) == 0:
        return None
    q = chart_q98(params, skill_table)
    return None if not np.isfinite(q) or abs(q) >= Q_LIMIT else float(scale.neo_star(q))


def is_current_file(path) -> bool:
    """Whether a star_scale.json exists and is of the current kind (used by the builder to
    remake a core pack whose scale is of an older kind)."""
    return StarScale.load(path) is not None
