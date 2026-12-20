"""Chart recommendation: fit error and skill priorities (accuracies and quantiles in 0..1).

For a candidate chart (one mod combination) and the player's current skill:

  ha        expected accuracy of the player on the chart (the great/ok/miss model's
            mean of s_b (1 + s_a) / 2, see skill.py; accuracy stays the search criterion,
            the expected misses are only shown)
  hapower   the quantile q at which a balanced skill vector (every dimension at
            quantile q) gives the same expected accuracy ha
  fiterror  softplus(hapower) + 25e12 * sum over the search ranges of (distance outside it)^2

Search ranges (decision of 2026-11-30; before, the only range was target +- 1%):
  expected accuracy   [acc_min, acc_max]   (defaults 96% / 98%)
  FC probability      [fc_min, fc_max]     P(no miss on any note)   (default: not used)
  SS probability      [ss_min, ss_max]     P(every note great)      (default: not used)
Any bound may be left out (None: no limit on that side; both None: the range isn't used); at
least one bound must be set. A value inside every range used adds nothing; outside, the
distance (in the same 0..1 units for all three) is squared and weighted like before, so charts
inside all ranges come first and, among them, the lowest hapower wins. The target accuracy is
still required: the skill priorities are computed at it.
FC and SS probabilities come from skill.NoteParams.stats (sums of log-sigmoids).

With a skill priority (dimension k):
  a(x) = softplus(x) + x/1e4            quantile of the ordinary dimensions on the path
  b(x) = 2 softplus(x) + x/1e4          quantile of the prioritized dimension
  x_c: expected accuracy = target with every dimension at a(x)
  x_p: expected accuracy = target with dimension k at b(x), the others at a(x)
  chartpower = softplus(x_c), prioritypower = softplus(x_p)
  priority_k = chartpower / prioritypower - 1          (>= 0: see below)
  fiterror /= priority_k^5

Why softplus (not a) in the powers: b(x) > a(x) for every x, so x_p <= x_c, and
softplus is positive and increasing, hence priority >= 0 always. With a(x)
(which is negative for x < -7.2315) very easy charts could get a negative
priority and jump to the top of the ranking. (Decision of 2026-11-16.)

Safeguards against rounding:
  * priority is computed as expm1(log softplus(x_c) - log softplus(x_p)), stable when
    the two are nearly equal and when softplus underflows (x << 0, where log softplus(x) ~ x);
  * priorities below PRIORITY_FLOOR (incl. tiny negatives from root-finding noise and
    exact zeros) are set to PRIORITY_FLOOR, so the division stays finite and such charts
    sink to the bottom;
  * roots are bracketed (expanding the bracket as needed) and refined with the Illinois
    method plus bisection fallback; a target that can't be bracketed gives the bracket
    end, not an error. The paths a(x), b(x) keep the x/1e4 term, so the search does go
    below quantile 0 for very easy charts (only the powers drop it);
  * hapower solves for ha clamped to [1e-12, 1 - 1e-12] (see hapower()).

hitpower (the neo ★ scale's basis, decision of 2026-12-10, see starscale.py) is the same kind of
balanced quantile, for the expected share of notes hit (not missed) instead of the accuracy.
"""
from __future__ import annotations

import math

import numpy as np

WINDOW = 0.01                       # default expected-accuracy range: target +- 1%
PENALTY = 25e12
CRITERIA = ("acc", "fc", "ss")      # range keys: expected accuracy, FC probability, SS probability
PRIORITY_FLOOR = 1e-9
X_TOL = 1e-11
DIMENSIONS = ["α", "β", "γ", "δ", "ε"]
DIMENSION_NAMES = ["alpha", "beta", "gamma", "delta", "epsilon"]


def softplus(x: float) -> float:
    return float(np.logaddexp(0.0, x))


def log_softplus(x: float) -> float:
    """log(softplus(x)), accurate for very negative x (softplus ~ exp(x))."""
    if x < -30.0:
        return x - 0.5 * math.exp(x)          # log(log1p(e^x)) = x - e^x/2 + O(e^2x)
    return math.log(softplus(x))


def path_a(x: float) -> float:
    return softplus(x) + x / 1e4


def path_b(x: float) -> float:
    return 2.0 * softplus(x) + x / 1e4


class ChartModel:
    """Fast expected accuracy (and misses) for one chart variant as a function of skill
    quantiles. params: skill.NoteParams."""

    def __init__(self, params, table):
        self.params = params.as_float64()
        self.table = table
        self.n = len(self.params)

    def accuracy_at_skill(self, skill) -> float:
        return self.params.expected(skill)[0]

    def misses_at_skill(self, skill) -> float:
        return self.params.expected(skill)[1]

    def stats_at_skill(self, skill) -> dict:
        return self.params.stats(skill)

    def accuracy_at_quantiles(self, q) -> float:
        return self.accuracy_at_skill(self.table.values_at(q))

    def miss_share_at_quantiles(self, q) -> float:
        """Expected share of notes missed: expected misses / notes."""
        return self.misses_at_skill(self.table.values_at(q)) / self.n

    def hit_rate_at_quantiles(self, q) -> float:
        """Expected share of notes hit (great or ok, i.e. not missed)."""
        return 1.0 - self.miss_share_at_quantiles(q)


def solve_increasing(g, lo: float, hi: float, lo_limit: float, hi_limit: float, xtol: float = X_TOL,
                     max_iter: int = 200) -> float:
    """Root of an increasing function g (g(lo) < 0 < g(hi) after bracket expansion).
    Returns the bracket end if the root lies beyond the limits."""
    glo, ghi = g(lo), g(hi)
    step = max(hi - lo, 1.0)
    while glo > 0:                                    # expand downwards
        if lo <= lo_limit:
            return lo_limit
        hi, ghi = lo, glo
        lo = max(lo - step, lo_limit)
        step *= 2
        glo = g(lo)
    step = max(hi - lo, 1.0)
    while ghi < 0:                                    # expand upwards
        if hi >= hi_limit:
            return hi_limit
        lo, glo = hi, ghi
        hi = min(hi + step, hi_limit)
        step *= 2
        ghi = g(hi)
    if glo == 0:
        return lo
    if ghi == 0:
        return hi
    side = 0
    width = hi - lo
    bisect_next = False
    for _ in range(max_iter):
        if hi - lo <= xtol * (1.0 + abs(lo) + abs(hi)):
            break
        if bisect_next or ghi == glo:
            x = 0.5 * (lo + hi)
        else:
            x = (lo * ghi - hi * glo) / (ghi - glo)          # regula falsi (Illinois)
            if not lo < x < hi:
                x = 0.5 * (lo + hi)
        gx = g(x)
        if gx == 0:
            return x
        if gx < 0:
            lo, glo = x, gx
            if side == -1:
                ghi *= 0.5
            side = -1
        else:
            hi, ghi = x, gx
            if side == +1:
                glo *= 0.5
            side = +1
        new_width = hi - lo
        bisect_next = new_width > 0.7 * width
        width = new_width
    return 0.5 * (lo + hi)


HA_CLAMP = 1e-12


def hapower(cm: ChartModel, ha: float) -> float:
    """Balanced quantile giving expected accuracy ha. ha is clamped to
    [1e-12, 1 - 1e-12]: an expected accuracy that rounds to exactly 0 or 1 has no finite
    root, and solving for the clamped value gives a well-defined quantile that keeps
    decreasing as the chart gets easier (instead of wherever rounding first reaches 1)."""
    h = min(max(float(ha), HA_CLAMP), 1.0 - HA_CLAMP)
    return solve_increasing(lambda q: cm.accuracy_at_quantiles(np.full(5, q)) - h,
                            -1.0, 2.0, -1e4, 1e4)


def hitpower(cm: ChartModel, rate: float) -> float:
    """Balanced quantile at which the expected share of notes hit (not missed) is rate (the
    neo ★ scale's basis, starscale.py). Clamped like hapower."""
    miss = 1.0 - min(max(float(rate), HA_CLAMP), 1.0 - HA_CLAMP)
    # solved on the miss share (small numbers stay exact for easy charts), which decreases with skill
    return solve_increasing(lambda q: miss - cm.miss_share_at_quantiles(np.full(5, q)),
                            -1.0, 2.0, -1e4, 1e4)


def solve_x(cm: ChartModel, target: float, priority_dim: int | None = None) -> float:
    """x such that the path quantiles (a(x) everywhere, b(x) in priority_dim) reach target."""
    def g(x):
        q = np.full(5, path_a(x))
        if priority_dim is not None:
            q[priority_dim] = path_b(x)
        return cm.accuracy_at_quantiles(q) - target

    return solve_increasing(g, -5.0, 5.0, -1e8, 1e4)


def priority_from_x(x_c: float, x_p: float) -> float:
    """chartpower / prioritypower - 1 with powers = softplus(x); floored (see module doc)."""
    p = math.expm1(log_softplus(x_c) - log_softplus(x_p))
    if not math.isfinite(p) or p < PRIORITY_FLOOR:
        return PRIORITY_FLOOR
    return p


def range_distance(value: float, lo: float | None, hi: float | None) -> float:
    """How far value lies outside [lo, hi] (0 inside; a None bound is no limit)."""
    if lo is not None and value < lo:
        return lo - value
    if hi is not None and value > hi:
        return value - hi
    return 0.0


def window_penalty(ha: float, target: float) -> float:
    """The old single range target +- 1% (kept for reference/tests)."""
    return PENALTY * range_distance(ha, target - WINDOW, target + WINDOW) ** 2


def default_criteria(target: float) -> dict:
    return {"acc": (target - WINDOW, target + WINDOW), "fc": (None, None), "ss": (None, None)}


def criteria_used(criteria: dict) -> list[str]:
    return [k for k in CRITERIA if any(b is not None for b in criteria.get(k, (None, None)))]


def check_ranges(values: dict, criteria: dict) -> tuple[float, dict]:
    """(penalty, {key: inside?} for the ranges used) for values {'acc', 'fc', 'ss'}."""
    penalty, inside = 0.0, {}
    for k in criteria_used(criteria):
        lo, hi = criteria[k]
        d = range_distance(values[k], lo, hi)
        penalty += PENALTY * d * d
        inside[k] = d == 0.0
    return penalty, inside


def evaluate(cm: ChartModel, skill, target: float, priority_dim: int | None = None,
             criteria: dict | None = None) -> dict:
    """Fit error of one chart variant (plus what's needed to reuse later). criteria:
    {'acc'|'fc'|'ss': (lo, hi)}; default: expected accuracy within target +- 1%."""
    criteria = default_criteria(target) if criteria is None else criteria
    st = cm.stats_at_skill(skill)
    ha = st["accuracy"]
    hp = hapower(cm, ha)
    penalty, inside = check_ranges({"acc": ha, "fc": st["fc"], "ss": st["ss"]}, criteria)
    fit = softplus(hp) + penalty
    out = dict(ha=ha, misses=st["misses"], fc=st["fc"], ss=st["ss"], log_fc=st["log_fc"], log_ss=st["log_ss"],
               hapower=hp, in_window=all(inside.values()), in_range=inside, priorities={}, x_c=None)
    if priority_dim is not None:
        out["x_c"] = solve_x(cm, target)
        pr = priority_from_x(out["x_c"], solve_x(cm, target, priority_dim))
        out["priorities"][priority_dim] = pr
        fit = fit / pr ** 5
    out["fiterror"] = fit
    return out


def all_priorities(cm: ChartModel, target: float, known: dict | None = None, x_c: float | None = None) -> list[float]:
    """Priority of every dimension (reusing x_c and any priority already computed)."""
    known = dict(known or {})
    if x_c is None:
        x_c = solve_x(cm, target)
    return [known[k] if k in known else priority_from_x(x_c, solve_x(cm, target, k)) for k in range(5)]
