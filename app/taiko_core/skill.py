"""Skill maths: expected accuracy and misses, skill estimation from plays, and skill
quantiles needed for a target accuracy along a direction.

Judgment model (same as training, without the per-note confidence weight W_j). For note j
and skill s (5 dimensions), two logits with their own slopes and one bias each:
    x_b = slope_b . s - bias_b           P(hit)         = sigmoid(x_b) = s_b
    x_a = slope_a . s - bias_a           P(great | hit) = sigmoid(x_a) = s_a
    P(great) = s_a s_b,   P(ok) = (1 - s_a) s_b,   P(miss) = 1 - s_b
    expected accuracy of the note = P(great) + P(ok) / 2 = s_b (1 + s_a) / 2
    chart: expected accuracy = mean over notes, expected misses = sum over notes of 1 - s_b
Slopes are >= 0, so both probabilities (and the expected accuracy) increase with every
skill dimension.

Skill estimation maximizes the recency-weighted multinomial log-likelihood of each play's
judgment fractions g, o, m (great, ok, miss; g + o + m = 1, the same for every note of the
play):
    sum_plays sum_notes w_pj [ g x_a - (g + o) softplus(x_a) + (g + o) x_b - softplus(x_b) ]
(= g log P(great) + o log P(ok) + m log P(miss)), concave in s. The fractions come from
the play's accuracy and miss count (judgments_from_accuracy); plays without a miss count
(entered before miss counts existed) are left out.

Per-note weights (decision of 2026-11-18; before, each whole play had 0.99^(n-1)):
    w = 0.99 ^ ((m - 1) / 650)
where m counts notes backwards in time: m = 1 is the last note of the most recent
play, m = 2 the note before it, ..., continuing into the previous plays. So the
weight falls by a factor 0.99 every 650 notes, and a long play fades more than a
short one. At most the 1000 most recent plays are used (by then the weights are
negligible anyway).

Regularization (decisions of 2026-11-18): the loss to minimize is

    -(weighted log-likelihood above) + VARIANCE_WEIGHT * Var(z_1, ..., z_5)
    z_k = (s_k - median_k) / sigma_k            (normal-equivalent score of dimension k)

median_k and sigma_k come from the quantile table: the median, and the interquartile
range / 1.349, i.e. z is the normal score (probit of the quantile) the skill would have if
dimension k were normally distributed. Var is the sample variance over the five
dimensions (divided by 5 - 1, like Mathematica's Variance). It pulls the dimensions
towards each other (a balanced player), more strongly the fewer notes there are.

Why z is AFFINE in s (and not the exact probit of the quantile): with z affine, the
penalty is a convex quadratic in s, the log-likelihood is concave, so the whole loss is
strictly convex: any local minimum is THE global minimum, and Newton's method converges
to it from anywhere. A penalty on the quantiles themselves (tried first, weight 4000)
made the loss non-convex (the quantile mapping is S-shaped, nearly flat at both ends) and
the solver could stop in a worse local minimum; the exact probit of the quantile is not
affine either (the skill distributions are not normal), so it gives no guarantee.
Trade-off: the distributions have long upper tails, so near the top z grows faster than
the probit (e.g. a dimension at the 99th percentile can have z 3-7 instead of 2.33): top
players' imbalances are penalized more than with exact normal scores.

VARIANCE_WEIGHT = 150 (2026-11-18, after testing; first 4000 / (2 pi) ~ 637, which was
about as strong as the weight 4000 on quantiles near the median, where dz/dq = sqrt(2 pi)). The term is added to the weighted SUM over
notes, not to an average: with a long play history the weights add up to about
650 / -ln(0.99) ~ 65,000 notes.

Newton's method (with backtracking): the penalty's Hessian is the constant
VARIANCE_WEIGHT * 2/(5-1) * D (I - 11'/5) D, D = diag(1/sigma_k). A very weak Gaussian
prior around a reference skill (default: the previous estimate) keeps the estimate finite
when every play is 100% (or 0%); with real play counts it has no visible effect.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

RECENCY_DECAY = 0.99        # weight factor ...
RECENCY_NOTES = 650.0       # ... per this many notes, counted backwards from the newest note
MAX_PLAYS = 1000
VARIANCE_WEIGHT = 150.0     # weight of Var(normal-equivalent scores); see the docstring
PRIOR_PRECISION = 1.0       # in skill units^-2; one note at p=0.5 with slope 1 has curvature 0.25


def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(x, np.float64)))


def _sigmoid_and_log(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(sigmoid(x), log sigmoid(x)), stable for any x (see NoteParams.stats)."""
    e = np.exp(-np.abs(x))
    inv = 1.0 / (1.0 + e)
    sig = np.where(x >= 0, inv, e * inv)
    return sig, -(np.log1p(e) + np.maximum(-x, 0.0))


@dataclass
class NoteParams:
    """Per-note values of one chart variant (chart + mod combination), from the note net."""
    slope_a: np.ndarray      # (n, 5) >= 0   great-given-hit head
    slope_b: np.ndarray      # (n, 5) >= 0   hit head
    bias_a: np.ndarray       # (n,)
    bias_b: np.ndarray       # (n,)

    def __len__(self) -> int:
        return len(self.slope_a)

    def as_float64(self) -> "NoteParams":
        return NoteParams(*(np.asarray(v, np.float64) for v in (self.slope_a, self.slope_b, self.bias_a, self.bias_b)))

    def logits(self, skill) -> tuple[np.ndarray, np.ndarray]:
        s = np.asarray(skill, np.float64)
        return (np.asarray(self.slope_a, np.float64) @ s - np.asarray(self.bias_a, np.float64),
                np.asarray(self.slope_b, np.float64) @ s - np.asarray(self.bias_b, np.float64))

    def per_note(self, skill) -> tuple[np.ndarray, np.ndarray]:
        """(expected accuracy, miss chance) of every note."""
        x_a, x_b = self.logits(skill)
        s_a, s_b = sigmoid(x_a), sigmoid(x_b)
        return 0.5 * s_b * (1.0 + s_a), 1.0 - s_b

    def stats(self, skill) -> dict:
        """Everything the recommendations need, in one pass over the notes:
            accuracy   mean of s_b (1 + s_a) / 2                (expected accuracy, 0..1)
            misses     sum of 1 - s_b                           (expected number of misses)
            log_fc     log P(full combo) = sum log s_b          (no miss on any note)
            log_ss     log P(SS) = sum (log s_a + log s_b)      (every note great)
            fc, ss     exp(log_fc), exp(log_ss)
        Notes are taken as independent given the skill (the model's assumption), so the
        chances multiply; they are summed as logs instead, because a product of thousands of
        probabilities loses precision and underflows to 0 long before its log does.
        Stable for any logit: with e = exp(-|x|) <= 1 (never overflows),
            sigmoid(x)     = 1 / (1 + e)  for x >= 0,   e / (1 + e)  for x < 0
            log sigmoid(x) = -(log1p(e) + max(-x, 0))      (= -softplus(-x))
        so each head costs one exp and one log1p per note."""
        if len(self) == 0:
            nan = float("nan")
            return dict(accuracy=nan, misses=nan, log_fc=nan, log_ss=nan, fc=nan, ss=nan)
        x_a, x_b = self.logits(skill)
        s_a, ls_a = _sigmoid_and_log(x_a)
        s_b, ls_b = _sigmoid_and_log(x_b)
        log_fc = float(ls_b.sum())
        log_ss = log_fc + float(ls_a.sum())
        return dict(accuracy=float((0.5 * s_b * (1.0 + s_a)).mean()), misses=float((1.0 - s_b).sum()),
                    log_fc=log_fc, log_ss=log_ss, fc=math.exp(log_fc), ss=math.exp(log_ss))

    def expected(self, skill) -> tuple[float, float]:
        """(expected accuracy 0..1, expected number of misses)."""
        if len(self) == 0:
            return float("nan"), float("nan")
        acc, miss = self.per_note(skill)
        return float(acc.mean()), float(miss.sum())


def expected_accuracy(params: NoteParams, skill) -> float:
    return params.expected(skill)[0]


def expected_misses(params: NoteParams, skill) -> float:
    return params.expected(skill)[1]


# --------------------------------------------------------------------------- judgments
ACC_STEP = 0.0001       # accuracies are typed with 2 decimals in percent (0.01 percentage points)
_EPS = 1e-12


class ImpossiblePlay(ValueError):
    """An accuracy / miss count combination that no play on the chart can have.
    .nearest: the closest achievable accuracies (0..1), if that's the problem."""

    def __init__(self, message: str, nearest: list[float] | None = None):
        super().__init__(message)
        self.nearest = nearest or []


def accuracy_range(n_notes: int, misses: int) -> tuple[float, float]:
    """(lowest, highest) accuracy with this many misses: all other notes ok / all great."""
    return (n_notes - misses) / (2.0 * n_notes), (n_notes - misses) / float(n_notes)


def accuracy_shown(accuracy: float) -> float:
    """What osu! shows for an accuracy (0..1): 2 decimals in percent, the rest cut off."""
    return math.floor(accuracy * 10000.0 + 1e-6) / 10000.0


def accuracy_matches(true_accuracy: float, typed: float) -> bool:
    """Whether a play with this exact accuracy can be typed as `typed` (2 decimals in percent):
    cut off after 2 decimals, as osu! shows it (typed <= true < typed + 0.01 points), or rounded
    (|true - typed| <= 0.005 points). Together: typed - 0.005 <= true < typed + 0.01 points."""
    return typed - ACC_STEP / 2 - _EPS <= true_accuracy < typed + ACC_STEP - _EPS


def _misses_text(m: int) -> str:
    return f"{m:,} miss" + ("" if m == 1 else "es")


def judgments_from_accuracy(accuracy: float, misses, n_notes: int) -> tuple[int, int, int]:
    """(great, ok, miss) counts of a play from its accuracy (0..1, typed with 2 decimals in
    percent) and miss count, on a chart with n_notes notes:
        accuracy = (great + ok / 2) / n,  great + ok + miss = n  ->  ok = 2 (n - miss - accuracy n)
    The typed accuracy may be the exact one cut off after 2 decimals (what osu! shows: 208.5/210
    = 99.2857% shows as 99.28%) or rounded (99.29%); see accuracy_matches. If two ok counts fit
    (only on charts with more than about 3,300 notes), the one that osu!'s cut-off display gives
    wins. Raises ImpossiblePlay if no whole number of oks fits; .nearest then has the closest
    achievable accuracies."""
    n = int(n_notes)
    if n <= 0:
        raise ImpossiblePlay("the chart has no notes")
    try:
        m = int(misses)
    except (TypeError, ValueError):
        raise ImpossiblePlay("the miss count must be a whole number, 0 or more") from None
    if m != misses or m < 0:
        raise ImpossiblePlay("the miss count must be a whole number, 0 or more")
    if m > n:
        raise ImpossiblePlay(f"the chart has only {n:,} notes, so it can't have {_misses_text(m)}")
    lo, hi = accuracy_range(n, m)
    low_end, high_end = accuracy - ACC_STEP / 2 - _EPS, accuracy + ACC_STEP - _EPS     # accepted true values
    if low_end > hi or high_end <= lo:
        bound = hi if accuracy > hi else lo
        raise ImpossiblePlay(
            f"with {_misses_text(m)} on this chart ({n:,} notes) the accuracy can only be between "
            f"{lo * 100:.2f}% (every other note ok) and {hi * 100:.2f}% (every other note great)", [bound])

    def acc_of(k):
        return (n - m - k / 2.0) / n

    k_lo = max(0, math.floor(2.0 * (n - m - high_end * n)) - 1)
    k_hi = min(n - m, math.ceil(2.0 * (n - m - low_end * n)) + 1)
    fits = [k for k in range(k_lo, k_hi + 1) if accuracy_matches(acc_of(k), accuracy)]
    if not fits:
        k0 = int(round(min(max(2.0 * (n - m - accuracy * n), 0.0), n - m)))
        near = [acc_of(k) for k in range(k0 - 3, k0 + 4) if 0 <= k <= n - m]
        below = max([a for a in near if a < accuracy], default=None)
        above = min([a for a in near if a > accuracy], default=None)
        nearest = [a for a in (below, above) if a is not None]
        raise ImpossiblePlay(
            f"no play with {_misses_text(m)} on this chart ({n:,} notes) shows {accuracy * 100:.2f}%: each ok "
            f"lowers the accuracy by {50.0 / n:.3f} percentage points. Nearest possible: "
            + " or ".join(f"{a * 100:.3f}% (osu! shows {accuracy_shown(a) * 100:.2f}%)" for a in nearest), nearest)
    cut = [k for k in fits if acc_of(k) >= accuracy - _EPS]          # what osu!'s display gives
    if cut:
        ok = min(cut, key=lambda k: abs(acc_of(k) - (accuracy + ACC_STEP / 2)))
    else:
        ok = min(fits, key=lambda k: abs(acc_of(k) - accuracy))
    return n - m - ok, ok, m


def judgment_fractions(accuracy: float, misses, n_notes: int) -> tuple[float, float, float]:
    g, o, m = judgments_from_accuracy(accuracy, misses, n_notes)
    return g / n_notes, o / n_notes, m / n_notes


# --------------------------------------------------------------------------- estimation
@dataclass
class PlayData:
    params: NoteParams
    judgments: tuple[float, float, float]     # great, ok, miss fractions (sum 1)


def recency_weights(note_counts, decay: float = RECENCY_DECAY, span: float = RECENCY_NOTES) -> np.ndarray:
    """Per-note weights for plays ordered OLDEST first (notes in chart order), concatenated:
    the last note of the most recent play gets 1, the m-th note counting backwards gets
    decay ** ((m - 1) / span)."""
    n = int(np.sum(note_counts))
    return decay ** (np.arange(n - 1, -1, -1, dtype=np.float64) / span)


def estimate_skill(plays: list[PlayData], prior_mean, prior_precision: float = PRIOR_PRECISION,
                   decay: float = RECENCY_DECAY, max_plays: int = MAX_PLAYS, max_iter: int = 100,
                   span: float = RECENCY_NOTES, quantile_table=None, variance_weight: float = VARIANCE_WEIGHT,
                   tol: float = 1e-9, progress=None) -> tuple[np.ndarray, dict]:
    """plays: oldest first (only plays with known judgments). Returns (skill vector, info). The variance regularization
    needs the quantile table; without one (quantile_table=None) it is left out."""
    prior_mean = np.asarray(prior_mean, np.float64)
    plays = plays[-max_plays:]
    if not plays:
        return prior_mean.copy(), {"iterations": 0, "notes": 0, "plays": 0}
    pa = [p.params.as_float64() for p in plays]
    a_a = np.concatenate([p.slope_a for p in pa])                                         # (N, D)
    a_b = np.concatenate([p.slope_b for p in pa])
    c_a = np.concatenate([p.bias_a for p in pa])                                          # (N,)
    c_b = np.concatenate([p.bias_b for p in pa])
    counts = [len(p) for p in pa]
    jf = np.asarray([p.judgments for p in plays], np.float64)
    great = np.repeat(jf[:, 0], counts)
    hit = np.repeat(jf[:, 0] + jf[:, 1], counts)
    w = recency_weights(counts, decay, span)                                              # (N,) per note
    d = a_a.shape[1]
    lam = float(variance_weight) if quantile_table is not None else 0.0
    centering = np.eye(d) - np.full((d, d), 1.0 / d)
    if lam:
        median, sigma = quantile_table.normal_scale()
        inv_sigma = 1.0 / sigma
        pen_h = lam * (2.0 / (d - 1)) * (inv_sigma[:, None] * centering * inv_sigma[None, :])   # constant

    def scores(s):
        return (s - median) * inv_sigma

    def variance_penalty(s):
        if lam == 0.0:
            return 0.0
        return lam * float(np.var(scores(s), ddof=1))

    def objective(s):                                       # maximized (= minus the loss): concave
        x_a, x_b = a_a @ s - c_a, a_b @ s - c_b
        ll = (w * (great * x_a - hit * np.logaddexp(0.0, x_a) + hit * x_b - np.logaddexp(0.0, x_b))).sum()
        return ll - 0.5 * prior_precision * ((s - prior_mean) ** 2).sum() - variance_penalty(s)

    s = prior_mean.copy()
    f = objective(s)
    it = 0
    for it in range(1, max_iter + 1):
        p_a, p_b = sigmoid(a_a @ s - c_a), sigmoid(a_b @ s - c_b)
        g = a_a.T @ (w * (great - hit * p_a)) + a_b.T @ (w * (hit - p_b)) - prior_precision * (s - prior_mean)
        h = ((a_a * (w * hit * p_a * (1 - p_a))[:, None]).T @ a_a                       # = -Hessian
             + (a_b * (w * p_b * (1 - p_b))[:, None]).T @ a_b + prior_precision * np.eye(d))
        if lam:
            z = scores(s)
            g = g - lam * (2.0 / (d - 1)) * inv_sigma * (z - z.mean())
            h = h + pen_h
        step = np.linalg.solve(h, g)
        t = 1.0
        while True:                                                                      # backtracking
            s_new = s + t * step
            f_new = objective(s_new)
            if f_new >= f - 1e-12:
                break
            if t < 1e-8:                             # rounding level: nothing better along the step
                s_new, f_new = s, f
                break
            t *= 0.5
        converged = abs(f_new - f) <= tol * (1 + abs(f)) and np.abs(s_new - s).max() < 1e-7
        s, f = s_new, f_new
        if progress:
            progress(min(it / 20, 0.99))
        if converged:
            break
    return s, {"iterations": it, "notes": int(len(w)), "plays": len(plays), "objective": float(f),
               "variance_penalty": variance_penalty(s)}


# --------------------------------------------------------------------------- pp rank -> quantile
RANK_POINTS = [(1.0, 1.0), (10_000.0, 0.3), (100_000.0, 0.01)]


def rank_to_quantile(rank: float) -> float:
    """Representative skill quantile for a global taiko pp rank: piecewise linear in
    log10(rank) through (1, 1.0), (10,000, 0.3), (100,000, 0.01); continued linearly
    beyond rank 100,000 (may go below 0)."""
    r = np.log10(max(float(rank), 1.0))
    xs = [np.log10(p[0]) for p in RANK_POINTS]
    ys = [p[1] for p in RANK_POINTS]
    if r <= xs[-1]:
        return float(np.interp(r, xs, ys))
    slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
    return float(ys[-1] + (r - xs[-1]) * slope)


# --------------------------------------------------------------------------- direction search
def quantiles_for_accuracy(params: NoteParams, table, direction, target: float,
                           t_limit: float = 50.0, iters: int = 80) -> np.ndarray | None:
    """Skill quantiles q = t * direction (t scalar) at which the chart's expected
    accuracy equals `target` (0..1). Starts from quantile 0 in every dimension and
    moves along `direction` (e.g. [1,1,1,1,1] balanced, [2,1,1,1,1] strong in dim 1).
    Returns the quantile vector, or None if unreachable within |t| <= t_limit."""
    direction = np.asarray(direction, np.float64)
    if not 0.0 < target < 1.0 or np.any(direction < 0) or not np.any(direction > 0):
        raise ValueError("target must be in (0, 1) and direction non-negative and non-zero")

    def acc(t):
        return expected_accuracy(params, table.values_at(t * direction))

    lo, hi = 0.0, 1.0
    a_lo, a_hi = acc(lo), acc(hi)
    while a_lo > target:                       # need quantiles below 0
        hi, a_hi = lo, a_lo
        lo = -1.0 if lo == 0 else lo * 2
        if lo < -t_limit:
            return None
        a_lo = acc(lo)
    while a_hi < target:                       # need quantiles above 1
        lo, a_lo = hi, a_hi
        hi *= 2
        if hi > t_limit:
            return None
        a_hi = acc(hi)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if acc(mid) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-7:
            break
    return 0.5 * (lo + hi) * direction
