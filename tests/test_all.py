"""Self-checks for the osu!taiko recommender app and builders.

    python tests/test_all.py

Needs numpy; the builder / NumPy-vs-PyTorch checks also need torch and the
difficulty_nn + taiko_pipeline folders (found like the builders do: OTR_CODE_DIR, else "code_dir"
in builder/local_paths.json, else next to taiko_app); the GUI check needs PySide6.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent           # taiko_app
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "builder"))
from build_common import CODE_DIR as CLAUDE  # noqa: E402  (folder with difficulty_nn + taiko_pipeline)

sys.path.insert(0, str(CLAUDE / "taiko_pipeline"))
sys.path.insert(0, str(CLAUDE / "difficulty_nn"))

FAILS = []
OSU_DIR = Path(os.environ.get("TAIKO_TEST_OSU_DIR", ""))
SHOTS = os.environ.get("TAIKO_TEST_SHOTS")             # folder: save screenshots of some GUI states there


def shot(widget, name: str):
    if SHOTS:
        Path(SHOTS).mkdir(parents=True, exist_ok=True)
        widget.grab().save(str(Path(SHOTS) / f"{name}.png"))


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


# ------------------------------------------------------------------------------ unit checks
def test_starscale():
    from taiko_core.quantiles import QuantileTable
    from taiko_core.skill import NoteParams
    from taiko_core.starscale import StarScale, chart_q98, is_current_file, neo_star_of, osu_star_mods

    rng = np.random.default_rng(7)
    q98 = rng.normal(0.4, 0.3, 5000)                       # skill needed to hit 98% of the notes (quantile units)
    stars = np.exp(rng.normal(1.5, 0.35, 5000))            # star ratings, independent draws
    sc = StarScale.from_pairs(q98, stars, meta={"n_pairs": 5000})
    t = sc.table
    check(t.D == 2 and t.K == 1000 and np.all(np.diff(t.values[0]) >= 0) and np.all(np.diff(t.values[1]) >= 0)
          and sc.meta["basis"] == "hit_rate" and sc.meta["target_hit_rate"] == 0.98 and "target_accuracy" not in sc.meta
          and sc.meta["n_pairs"] == 5000,
          "star scale: 1,000 keypoints of q98 and of star ratings, each sorted independently")
    probe = np.array([np.quantile(q98, 0.1), np.median(q98), np.quantile(q98, 0.9)])
    want = np.array([np.quantile(stars, 0.1), np.median(stars), np.quantile(stars, 0.9)])
    check(np.allclose(sc.neo_star(probe), want, rtol=2e-3),
          "star scale: a skill at rank r among the charts' q98 maps to the star rating at rank r")
    grid = np.linspace(-3.0, 4.0, 701)                     # inside and far outside the observed range
    back = sc.quantile(sc.neo_star(grid))
    check(np.allclose(back, grid, atol=1e-9) and np.all(np.diff(sc.neo_star(grid)) > 0),
          "star scale: quantile <-> neo ★ are exact inverses, increasing, also when extrapolated")
    lo_q, hi_q = t.values[0, 0], t.values[0, -1]
    s1 = (sc.neo_star(hi_q + 2.0) - sc.neo_star(hi_q + 1.0))
    expected_slope = t.slope_high[1] / t.slope_high[0]
    check(abs(s1 - expected_slope) < 1e-9 and abs((sc.neo_star(lo_q - 1.0) - sc.neo_star(lo_q - 2.0))
                                                  - t.slope_low[1] / t.slope_low[0]) < 1e-9,
          "star scale: linear beyond the ends, with the tail slopes over the outer 1% (as the skill table)")
    sc2 = StarScale.from_json(sc.to_json())
    check(np.allclose(sc2.neo_star(grid), sc.neo_star(grid)), "star scale: JSON round trip")
    check(osu_star_mods(8 | 64) == 64 and osu_star_mods(1024 | 16) == 16 and osu_star_mods(2) == 2,
          "osu!'s star rating ignores HD and FL: HDDT looks up DT's")
    # q98 is where a balanced player is expected to hit 98% of the notes (miss 2%)
    from taiko_core.recommend import ChartModel, hapower, hitpower

    skill_t = QuantileTable.from_samples(rng.normal(0, 1, (20_000, 5)), keypoints=1000)
    prm = random_params(rng, 400)
    q = chart_q98(prm, skill_t)
    acc, misses = prm.expected(skill_t.values_at(q))
    q_acc = hapower(ChartModel(prm, skill_t), 0.98)
    check(abs(misses / len(prm) - 0.02) < 1e-9 and acc < 0.98 and q < q_acc
          and abs(neo_star_of(prm, skill_t, sc) - float(sc.neo_star(q))) < 1e-12
          and neo_star_of(prm, skill_t, None) is None,
          f"q98: the balanced quantile at which 2% of the notes are expected to be missed ({q:.3f}; below the "
          f"98%-accuracy quantile {q_acc:.3f}, since an ok counts as a hit here but as half in the accuracy)")
    cm = ChartModel(prm, skill_t)
    easy = hitpower(cm, 1.0)
    check(np.isfinite(easy) and abs(hitpower(cm, 0.9) - q) > 0 and hitpower(cm, 0.9) < q
          and abs(cm.hit_rate_at_quantiles(np.full(5, hitpower(cm, 0.9))) - 0.9) < 1e-9,
          "hitpower: increasing in the hit rate, 100% clamped to a finite quantile")
    # an older scale file (98% expected accuracy, no "basis") is rejected: the app shows percentiles
    old = json.loads(sc.to_json())
    old["meta"] = {"target_accuracy": 0.98, "kind": "star_scale", "n_pairs": 5000}
    old_path = Path(tempfile.mkdtemp()) / "star_scale.json"
    old_path.write_text(json.dumps(old), encoding="utf-8")
    new_path = old_path.with_name("new.json")
    new_path.write_text(sc.to_json(), encoding="utf-8")
    try:
        StarScale.from_json(json.dumps(old))
        refused = False
    except ValueError:
        refused = True
    check(refused and StarScale.load(old_path) is None and not is_current_file(old_path) and is_current_file(new_path)
          and not is_current_file(old_path.with_name("missing.json")),
          "star scale: a file of the older kind (98% expected accuracy) is rejected")


def test_quantiles():
    from taiko_core.quantiles import QuantileTable

    rng = np.random.default_rng(0)
    samples = np.stack([rng.normal(0, 1, 200_000), rng.gamma(2, 1, 200_000), rng.uniform(-3, 5, 200_000),
                        rng.normal(5, 0.1, 200_000), rng.standard_t(3, 200_000)], axis=1)
    qt = QuantileTable.from_samples(samples, keypoints=1000, tail=0.01)
    qt = QuantileTable.from_json(qt.to_json())
    ok = True
    for d in range(5):
        qs = np.linspace(-0.5, 1.5, 4001)
        v = qt.value(d, qs)
        back = qt.quantile(d, v)
        ok &= np.allclose(back, qs, atol=1e-6) and np.all(np.diff(v) > 0)
    check(ok, "quantile table: reverse(direct(q)) == q on [-0.5, 1.5], strictly increasing")
    eps = 1e-9
    cont = all(abs(qt.value(d, 1 + eps) - qt.value(d, 1 - eps)) < 1e-4 and
               abs(qt.value(d, -eps) - qt.value(d, eps)) < 1e-4 and
               abs(qt.quantile(d, qt.values[d, -1] + eps) - 1) < 1e-6 and abs(qt.quantile(d, qt.values[d, 0] - eps)) < 1e-6
               for d in range(5))
    check(cont, "quantile table: continuous at quantile 0 and 1")
    d = 0
    s_hi = (qt.values[d, -1] - np.quantile(samples[:, d], 0.99)) / 0.01
    check(abs(qt.value(d, 1.1) - (qt.values[d, -1] + 0.1 * s_hi)) < 1e-9,
          "quantile table: linear continuation with the top-1% secant slope")
    check(abs(qt.value(0, 0.5) - np.median(samples[:, 0])) < 0.01 and abs(qt.quantile(0, 0.0) - 0.5) < 0.01,
          "quantile table: median of a normal sample")
    ties = QuantileTable.from_samples(np.r_[np.zeros(500), np.arange(1, 501)][:, None].astype(float), 101)
    check(abs(ties.quantile(0, 0.0) - 0.25) < 0.02, "quantile table: a value in a run of ties maps to the run's middle")


def random_params(rng, n, shift=0.0, slope_mean=0.6):
    """Random per-note values of the great/ok/miss model (misses rarer than oks)."""
    from taiko_core.skill import NoteParams

    return NoteParams(np.abs(rng.normal(slope_mean, 0.3, (n, 5))), np.abs(rng.normal(slope_mean, 0.3, (n, 5))),
                      rng.normal(-0.5 + shift, 1.5, n), rng.normal(-2.5 + shift, 1.5, n))


def model_judgments(params, skill):
    """(great, ok, miss) fractions the model expects on a chart."""
    from taiko_core.skill import sigmoid

    x_a, x_b = params.logits(skill)
    s_a, s_b = sigmoid(x_a), sigmoid(x_b)
    g, o = float((s_a * s_b).mean()), float(((1 - s_a) * s_b).mean())
    return g, o, 1.0 - g - o


def judgment_loglik(plays, sk, w=None):
    """Recency-weighted great/ok/miss log-likelihood, written out independently."""
    from taiko_core.skill import recency_weights

    cts = [len(p.params) for p in plays]
    w = recency_weights(cts) if w is None else w
    tot, k = 0.0, 0
    for p, n in zip(plays, cts):
        x_a, x_b = p.params.logits(sk)
        g, o, m = p.judgments
        pa = 1 / (1 + np.exp(-x_a))
        pb = 1 / (1 + np.exp(-x_b))
        ll = g * np.log(pa * pb) + o * np.log((1 - pa) * pb) + m * np.log(1 - pb)
        tot += float((w[k:k + n] * ll).sum())
        k += n
    return tot


def test_skill():
    from taiko_core.quantiles import QuantileTable
    from taiko_core.skill import (ImpossiblePlay, NoteParams, PlayData, accuracy_range, estimate_skill,
                                  expected_accuracy, expected_misses, judgment_fractions, judgments_from_accuracy,
                                  quantiles_for_accuracy, rank_to_quantile, recency_weights, sigmoid)

    rng = np.random.default_rng(1)
    true = np.array([1.0, -0.5, 0.3, 2.0, 0.0])
    plays = []
    for _ in range(300):
        prm = random_params(rng, int(rng.integers(100, 600)), rng.normal(0, 1))
        plays.append(PlayData(prm, model_judgments(prm, true)))
    # ---- the per-note maths
    prm = plays[0].params
    x_a, x_b = prm.logits(true)
    check(np.allclose(x_a, prm.slope_a @ true - prm.bias_a) and np.allclose(x_b, prm.slope_b @ true - prm.bias_b),
          "logits: x = slope . skill - bias, one bias per head")
    acc_j, miss_j = prm.per_note(true)
    g, o, m = model_judgments(prm, true)
    check(np.allclose(acc_j, sigmoid(x_b) * (1 + sigmoid(x_a)) / 2) and np.allclose(miss_j, 1 - sigmoid(x_b))
          and abs(expected_accuracy(prm, true) - (g + o / 2)) < 1e-12
          and abs(expected_misses(prm, true) - m * len(prm)) < 1e-9,
          "expected accuracy = mean s_b(1+s_a)/2 = great + ok/2; expected misses = sum (1 - s_b)")
    # ---- estimation
    est, info = estimate_skill(plays, prior_mean=np.zeros(5), prior_precision=0.0)
    cts = [len(p.params) for p in plays]
    W = recency_weights(cts)
    e = 1e-6
    gnum = np.array([(judgment_loglik(plays, est + e * d, W) - judgment_loglik(plays, est - e * d, W)) / (2 * e)
                     for d in np.eye(5)])
    check(np.abs(gnum).max() / W.sum() < 1e-6,
          f"skill estimate is the great/ok/miss likelihood maximum ({info['iterations']} Newton steps)")
    check(judgment_loglik(plays, est, W) >= judgment_loglik(plays, true, W) - 1e-6,
          "the estimate is at least as likely as the skill that generated the plays")
    err_est = np.mean([abs(expected_accuracy(p.params, est) - (p.judgments[0] + p.judgments[1] / 2)) for p in plays])
    err_miss = np.mean([abs(expected_misses(p.params, est) / len(p.params) - p.judgments[2]) for p in plays])
    check(err_est < 0.01 and err_miss < 0.01,
          f"estimated skill reproduces the plays (accuracy error {err_est * 100:.2f}%, "
          f"miss-rate error {err_miss * 100:.2f}%)")
    perfect = [PlayData(p.params, (1.0, 0.0, 0.0)) for p in plays[:3]]
    est2, _ = estimate_skill(perfect, prior_mean=np.zeros(5))
    check(np.all(np.isfinite(est2)), "skill estimate stays finite when every play is all greats")
    allmiss = [PlayData(p.params, (0.0, 0.0, 1.0)) for p in plays[:3]]
    est3, _ = estimate_skill(allmiss, prior_mean=np.zeros(5))
    check(np.all(np.isfinite(est3)) and np.all(est3 < est2), "... and when every note is a miss (lower skill)")
    w = recency_weights([2, 3])                     # older play: 2 notes; newest play: 3 notes
    check(np.allclose(w, 0.99 ** (np.array([4, 3, 2, 1, 0]) / 650)) and w[-1] == 1.0
          and abs(recency_weights([651])[0] - 0.99) < 1e-15,
          "recency weights per note: 0.99^((m-1)/650), m = 1 for the newest play's last note")
    wa = recency_weights([400, 250])
    check(abs(wa[0] - 0.99 ** (649 / 650)) < 1e-15 and abs(wa[399] - 0.99 ** (250 / 650)) < 1e-15,
          "older play's notes weighted by their distance in notes from the newest note")
    many = [plays[0]] * 1200
    _, info3 = estimate_skill(many, prior_mean=np.zeros(5))
    check(info3["plays"] == 1000, "only the 1000 most recent plays are used")

    # ---- accuracy + misses -> judgments
    check(judgments_from_accuracy(0.951, 3, 500) == (454, 43, 3), "95.10% with 3 misses on 500 notes = 454/43/3")
    check(judgments_from_accuracy(0.9286, 0, 7) == (6, 1, 0),
          "an accuracy shown with 2 decimals matches within 0.005 points (92.86% = 6 greats, 1 ok of 7)")

    def refused_acc(*a):
        try:
            judgments_from_accuracy(*a)
        except ImpossiblePlay:
            return True
        return False

    check(judgments_from_accuracy(0.9928, 0, 210) == (207, 3, 0) and judgments_from_accuracy(0.9929, 0, 210) == (207, 3, 0),
          "207 greats + 3 oks of 210 = 99.2857%: accepted as 99.28% (cut off, as osu! shows it) and 99.29% (rounded)")
    check(all(refused_acc(a, 0, 210) for a in (0.9927, 0.9930, 0.9926)),
          "...but not as 99.27% / 99.30% / 99.26% (no play with 0 misses on 210 notes shows those)")
    check(judgments_from_accuracy(0.9901, 0, 7000) == (6862, 138, 0),
          "a long chart where two ok counts fit 99.01%: the one osu!'s cut-off display gives wins (138 oks = 99.0143%, "
          "not 139 = 99.0071%, which only rounds to it)")
    from taiko_core.skill import accuracy_matches, accuracy_shown
    check(accuracy_shown(208.5 / 210) == 0.9928 and accuracy_shown(0.951) == 0.951 and accuracy_matches(0.9929, 0.9928) is False
          and accuracy_matches(0.99285, 0.9929) and accuracy_matches(0.99289999, 0.9928),
          "accuracy shown by osu! (cut off); typed values match from 0.005 below to just under 0.01 above")
    check(judgments_from_accuracy(1.0, 0, 321) == (321, 0, 0) and judgments_from_accuracy(0.0, 321, 321) == (0, 0, 321)
          and judgments_from_accuracy(0.5, 0, 10) == (0, 10, 0), "extremes: all great / all miss / all ok")
    check(np.allclose(judgment_fractions(0.951, 3, 500), (454 / 500, 43 / 500, 3 / 500)), "judgment fractions")
    check(accuracy_range(500, 3) == (497 / 1000, 497 / 500), "accuracy range with m misses: (n-m)/2n .. (n-m)/n")

    def refused(*a):
        try:
            judgments_from_accuracy(*a)
        except ImpossiblePlay as err:
            return err
        return None

    e1 = refused(0.999, 3, 500)
    check(e1 is not None and "99.40%" in str(e1) and "49.70%" in str(e1) and e1.nearest == [0.994],
          f"accuracy above what the misses allow is refused with the range ({e1})")
    e2 = refused(0.40, 3, 500)
    check(e2 is not None and e2.nearest == [0.497], "accuracy below 'every other note ok' is refused")
    e3 = refused(0.9512, 3, 500)
    check(e3 is not None and np.allclose(e3.nearest, [0.951, 0.952]) and "95.100% (osu! shows 95.10%)" in str(e3)
          and "95.200%" in str(e3),
          f"an accuracy between two possible ones is refused with both neighbours ({e3})")
    e4 = refused(0.5, 501, 500)
    e5 = refused(0.9, 1.5, 500)
    e6 = refused(0.9, -1, 500)
    check(e4 is not None and "only 500 notes" in str(e4) and e5 is not None and e6 is not None,
          "more misses than notes, fractional or negative misses are refused")

    check(abs(rank_to_quantile(1) - 1.0) < 1e-12 and abs(rank_to_quantile(10_000) - 0.3) < 1e-12 and
          abs(rank_to_quantile(100_000) - 0.01) < 1e-12, "pp rank -> quantile through (1, 1), (10k, 0.3), (100k, 0.01)")
    check(rank_to_quantile(1_000_000) < 0.01 and rank_to_quantile(1000) > 0.3, "pp rank extrapolates beyond 100k")

    samples = rng.normal(0, 1, (50_000, 5))
    qt = QuantileTable.from_samples(samples, 1000)
    # ---- variance regularization: loss + VARIANCE_WEIGHT * Var(normal-equivalent scores)
    from taiko_core import skill as SK
    xs = np.array([0.37, -2.9, 3.4, 0.0, -0.81])
    hstep = 1e-7
    fd = np.array([(qt.quantile(k, xs[k] + hstep) - qt.quantile(k, xs[k] - hstep)) / (2 * hstep) for k in range(5)])
    check(np.allclose(qt.quantile_slopes(xs), fd, rtol=1e-4), "quantile table: d quantile / d value (also in the tails)")
    med, sig = qt.normal_scale()
    check(np.allclose(med, qt.values_at(0.5)) and np.allclose(sig, 1.0, atol=0.05),
          "normal scale of a table built from N(0, 1) samples: median ~0, sigma ~1")
    few = plays[:4]
    s0, _ = estimate_skill(few, prior_mean=np.zeros(5))
    s0b, _ = estimate_skill(few, prior_mean=np.zeros(5), quantile_table=qt, variance_weight=0.0)
    s1, i1 = estimate_skill(few, prior_mean=np.zeros(5), quantile_table=qt)
    s2, _ = estimate_skill(few, prior_mean=np.zeros(5), quantile_table=qt, variance_weight=1e9)
    var = lambda sk: float(np.var((sk - med) / sig, ddof=1))                          # noqa: E731
    lam = SK.VARIANCE_WEIGHT
    check(lam == 150.0 and np.allclose(s0, s0b) and var(s0) > var(s1) > var(s2)
          and var(s2) < 1e-6 and abs(i1["variance_penalty"] - lam * var(s1)) < 1e-9,
          "variance term: weight x Var(normal-equivalent scores, n-1) pulls them together; default 150")
    # convex loss: the estimate doesn't depend on the start, even with an outlier keypoint
    gap_samples = rng.normal(0, 1, (50_000, 5))
    gap_samples[:3, 4] = -9.0
    qt_gap = QuantileTable.from_samples(gap_samples, 1000)
    gs = []
    for start_q in ([0.4, 0.4, 0.4, 0.4, 0.0], [0.4, 0.4, 0.4, 0.4, 1.0], [0.4] * 5, [0.0] * 5, [0.9] * 5, [1.0] * 5):
        sg, ig = estimate_skill(plays[:20], prior_mean=qt_gap.values_at(np.array(start_q)), prior_precision=0.0,
                                quantile_table=qt_gap)
        gs.append(sg)
    spread = max(np.abs(g - gs[0]).max() for g in gs)
    check(spread < 1e-6, f"regularized estimate is the same from every starting point (spread {spread:.1e})")
    # optimality: the loss is smooth, so its gradient must vanish at the estimate
    Wf = recency_weights([len(p.params) for p in few])

    def obj(sk):
        return judgment_loglik(few, sk, Wf) - 0.5 * (sk ** 2).sum() - lam * var(sk)

    gnum = np.array([(obj(s1 + e * np.eye(5)[k]) - obj(s1 - e * np.eye(5)[k])) / (2 * e) for k in range(5)])
    check(np.abs(gnum).max() < 1e-4 * Wf.sum(), f"regularized skill estimate is the optimum (|gradient| {np.abs(gnum).max():.1e})")
    # convexity: the loss along random lines through the estimate is convex (second differences >= 0)
    convex = True
    for dvec in rng.normal(0, 1, (20, 5)):
        ts = np.linspace(-0.5, 0.5, 41)
        vals = np.array([-obj(s1 + t * dvec) for t in ts])
        convex &= bool(np.all(np.diff(vals, 2) > -1e-6))
    check(convex, "the regularized great/ok/miss loss is convex along random lines (so the minimum is global)")
    prm = plays[0].params
    for direction in ([1, 1, 1, 1, 1], [2, 1, 1, 1, 1], [0, 1, 0, 0, 0]):
        q = quantiles_for_accuracy(prm, qt, direction, 0.9)
        acc = expected_accuracy(prm, qt.values_at(q))
        ratio_ok = np.allclose(q / max(q.max(), 1e-12) * max(direction), direction) if q.max() > 0 else True
        check(q is not None and abs(acc - 0.9) < 1e-5 and ratio_ok,
              f"quantiles for 90% along {direction}: {np.round(q, 3).tolist()} -> {acc * 100:.3f}%")
    easy = NoteParams(prm.slope_a, prm.slope_b, prm.bias_a - 20, prm.bias_b - 20)
    q_easy = quantiles_for_accuracy(easy, qt, [1, 1, 1, 1, 1], 0.6)
    check(q_easy is not None and q_easy[0] < 0, "a very easy chart needs quantiles below 0 (extrapolated)")

    # ---- FC / SS probabilities (sums of log-sigmoids)
    st = prm.stats(true)
    x_a, x_b = prm.logits(true)
    pa, pb = 1 / (1 + np.exp(-x_a)), 1 / (1 + np.exp(-x_b))
    check(abs(st["accuracy"] - expected_accuracy(prm, true)) < 1e-12 and abs(st["misses"] - expected_misses(prm, true)) < 1e-9
          and abs(st["log_fc"] - np.log(pb).sum()) < 1e-9 and abs(st["log_ss"] - np.log(pa * pb).sum()) < 1e-9
          and abs(st["fc"] - np.prod(pb)) <= 1e-9 * np.prod(pb) and abs(st["ss"] - np.prod(pa * pb)) <= 1e-9 * np.prod(pa * pb),
          "FC = prod P(hit), SS = prod P(great): computed as sums of log-sigmoids, same values")
    from taiko_core.skill import _sigmoid_and_log
    xs = np.array([-1000.0, -40, -1, 0, 1, 40, 1000])
    sg, lsg = _sigmoid_and_log(xs)
    check(np.all(np.isfinite(lsg)) and lsg[0] == -1000.0 and abs(lsg[5] + np.exp(-40)) < 1e-30 and sg[-1] == 1.0
          and sg[0] == 0.0 and abs(lsg[3] + np.log(2)) < 1e-15,
          "log sigmoid stays exact at extreme logits (log sigmoid(40) = -4e-18, not 0; -1000 -> -1000, no overflow)")
    long = NoteParams(*(np.tile(v, (40,) + (1,) * (v.ndim - 1)) for v in (prm.slope_a, prm.slope_b, prm.bias_a, prm.bias_b)))
    stl = long.stats(true)
    check(np.isfinite(stl["log_ss"]) and stl["log_ss"] < -745 and stl["ss"] == 0.0 and abs(stl["log_ss"] - 40 * st["log_ss"]) < 1e-6 * abs(stl["log_ss"]),
          f"a very long chart: P(SS) underflows to 0 but its log stays exact ({stl['log_ss']:.0f})")


def pytest_approx(x, tol=1e-12):
    class _A:
        def __eq__(self, other):
            return abs(other - x) <= tol
    return _A()


def test_recommend_math():
    from taiko_core import recommend as R
    from taiko_core.quantiles import QuantileTable

    rng = np.random.default_rng(0)
    qt = QuantileTable.from_samples(rng.normal(0, 1, (200_000, 5)), 1000)

    from taiko_core.skill import NoteParams

    def params(slope, bias5):
        """Both heads from one old-style chart: x_a = slope.(s - bias), x_b = x_a + 2 (fewer misses than oks)."""
        c = (slope * bias5).sum(1)
        return NoteParams(slope, slope.copy(), c, c - 2.0)

    def chart(bias_mean, n=400, seed=0, dims=None):
        r = np.random.default_rng(seed)
        slope = np.abs(r.normal(1.0, 0.3, (n, 5)))
        if dims is not None:
            slope[:, [k for k in range(5) if k not in dims]] *= 1e-3
        return R.ChartModel(params(slope, r.normal(bias_mean, 0.5, (n, 5))), qt)

    def brute_x(cm, target, k=None):                    # plain bisection on the user's paths
        lo, hi = -1e6, 50.0
        for _ in range(400):
            mid = 0.5 * (lo + hi)
            q = np.full(5, R.softplus(mid) + mid / 1e4)
            if k is not None:
                q[k] = 2 * R.softplus(mid) + mid / 1e4
            if cm.accuracy_at_quantiles(q) < target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    # 1. agreement with a direct evaluation of the formulas on a normal chart
    cm = chart(-0.5)
    ok = True
    for target in (0.9, 0.97):
        xc_b = brute_x(cm, target)
        for k in range(5):
            xp_b = brute_x(cm, target, k)
            want = R.softplus(xc_b) / R.softplus(xp_b) - 1
            got = R.priority_from_x(R.solve_x(cm, target), R.solve_x(cm, target, k))
            ok &= abs(got - want) < 1e-7 * max(1, want)
            q = np.full(5, R.path_a(R.solve_x(cm, target, k)))
            q[k] = R.path_b(R.solve_x(cm, target, k))
            ok &= abs(cm.accuracy_at_quantiles(q) - target) < 1e-10
    check(ok, "priority = softplus(x_c)/softplus(x_p) - 1 matches direct bisection; roots hit the target")

    # 2. the counterexample charts: never negative (was -0.85 .. -1.06 and -2e-14 with a(x) in the powers)
    easy = chart(-6.0)
    worst = min(R.priority_from_x(R.solve_x(easy, t), R.solve_x(easy, t, k))
                for t in (0.9, 0.95, 0.97, 0.99885, 0.9989, 0.999) for k in range(5))
    check(worst >= R.PRIORITY_FLOOR, f"easy chart: every priority >= floor (min {worst:.3g})")
    ultra = chart(-60.0)                                  # x underflows: softplus(x) = 0 in float64
    pr = [R.priority_from_x(R.solve_x(ultra, 0.97), R.solve_x(ultra, 0.97, k)) for k in range(5)]
    ev = R.evaluate(ultra, qt.values_at(0.3), 0.97, 0)
    check(all(np.isfinite(pr)) and min(pr) >= R.PRIORITY_FLOOR and np.isfinite(ev["fiterror"]) and ev["fiterror"] > 0,
          "ultra-easy chart (softplus underflow): finite, positive priorities and fit error")

    # 2b. termination / below-quantile-0 searches / saturated accuracies
    calls = {"n": 0}
    orig = R.ChartModel.accuracy_at_quantiles

    def counting(self, q):
        calls["n"] += 1
        return orig(self, q)

    R.ChartModel.accuracy_at_quantiles = counting
    try:
        xs = R.solve_x(ultra, 0.97)
        below = R.path_a(xs) < 0 and abs(ultra.accuracy_at_quantiles(np.full(5, R.path_a(xs))) - 0.97) < 1e-9
        calls["n"] = 0
        degenerate = R.ChartModel(params(np.full((50, 5), 1e-9), np.zeros((50, 5))), qt)   # ~45% at any skill
        x_deg = R.solve_x(degenerate, 0.97)
        n_deg = calls["n"]
    finally:
        R.ChartModel.accuracy_at_quantiles = orig
    check(below, "ultra-easy chart: the search goes below quantile 0 and hits the target exactly")
    check(x_deg == 1e4 and n_deg < 60, f"unreachable target: stops at the bracket limit ({n_deg} evaluations)")
    hp1 = R.hapower(ultra, 1.0)
    hp_easier = R.hapower(chart(-80.0), 1.0)
    check(np.isfinite(hp1) and hp_easier < hp1 and
          abs(ultra.accuracy_at_quantiles(np.full(5, hp1)) - (1 - R.HA_CLAMP)) < 1e-13,
          "ha rounding to exactly 100%: hapower well defined (accuracy 1 - 1e-12) and lower for an easier chart")

    # 3. hapower: the balanced quantile reproducing ha
    skill = qt.values_at([0.8, 0.2, 0.5, 0.6, 0.4])
    ha = cm.accuracy_at_skill(skill)
    hp = R.hapower(cm, ha)
    check(abs(cm.accuracy_at_quantiles(np.full(5, hp)) - ha) < 1e-10, f"hapower {hp:.4f} reproduces ha {ha * 100:.2f}%")

    # 4. a chart that only uses dimension 0 has a large alpha priority, ~0 for the others
    only0 = chart(-0.5, dims=[0])
    pr0 = R.all_priorities(only0, 0.97)
    check(pr0[0] > 0.3 and max(pr0[1:]) < 0.01, f"alpha-only chart: priorities {[round(p, 4) for p in pr0]}")
    reuse = R.all_priorities(only0, 0.97, known={0: 123.0})
    check(reuse[0] == 123.0, "all_priorities reuses an already computed priority")

    # 5. fit error: inside the window beats outside; lower hapower wins inside
    target = 0.97
    f_in = R.softplus(0.9) + R.window_penalty(0.975, target)
    f_out = R.softplus(-5.0) + R.window_penalty(0.9805, target)
    check(f_in < f_out and R.window_penalty(0.98, target) == 0 and R.window_penalty(0.96, target) == 0,
          "fit error: window target ± 1% (inclusive) dominates hapower")

    # 6. search ranges: expected accuracy, FC and SS probability
    check(R.range_distance(0.5, 0.6, None) == pytest_approx(0.1) and R.range_distance(0.9, None, 0.8) == pytest_approx(0.1)
          and R.range_distance(0.7, 0.6, 0.8) == 0 and R.range_distance(0.7, None, None) == 0,
          "range distance: 0 inside, distance to the nearest bound outside; None = no limit")
    crit = {"acc": (0.96, 0.98), "fc": (0.5, None), "ss": (None, None)}
    pen, inside = R.check_ranges({"acc": 0.97, "fc": 0.4, "ss": 0.01}, crit)
    check(R.criteria_used(crit) == ["acc", "fc"] and inside == {"acc": True, "fc": False}
          and abs(pen - R.PENALTY * 0.1 ** 2) < 1e-3, "ranges used: penalty = 25e12 x squared distance, summed; unused ranges ignored")
    skill = qt.values_at([0.8, 0.2, 0.5, 0.6, 0.4])
    ev_default = R.evaluate(cm, skill, 0.97)
    ev_same = R.evaluate(cm, skill, 0.97, criteria={"acc": (0.96, 0.98), "fc": (None, None), "ss": (None, None)})
    st = cm.stats_at_skill(skill)
    ev_fc = R.evaluate(cm, skill, 0.97, criteria={"acc": (None, None), "fc": (st["fc"] + 0.1, None), "ss": (None, None)})
    check(ev_default["fiterror"] == ev_same["fiterror"] and abs(ev_fc["fc"] - st["fc"]) < 1e-15
          and abs(ev_fc["fiterror"] - (R.softplus(ev_fc["hapower"]) + R.PENALTY * 0.1 ** 2)) < 1e-3 * R.PENALTY * 0.01
          and ev_fc["in_window"] is False and ev_fc["in_range"] == {"fc": False},
          "evaluate: default criteria = target ± 1%; an FC range adds its own penalty; in_window = inside every range used")


def make_old_format_db(path: Path, model_id: str = "old"):
    """A chart database as the previous app versions wrote it (format 1: slope + bias, 10 values)."""
    import sqlite3
    import zlib

    from taiko_core.chartdb import SCHEMA

    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    conn.executemany("INSERT INTO meta VALUES (?,?)", [("format", "taiko-chart-db"), ("format_version", "1"),
                                                      ("bits", "16"), ("kind", "complementary"), ("model_id", model_id)])
    for cid, md5 in ((1, "c" * 32), (2, "d" * 32)):
        conn.execute("INSERT INTO charts (chart_id, file_md5, title, osu_blob) VALUES (?,?,?,?)",
                     (cid, md5, f"old{cid}", zlib.compress(b"osu-" + bytes([48 + cid]))))
        for mods in (0, 64):
            q = np.zeros((10, 30), np.uint16)
            conn.execute("INSERT INTO variants VALUES (?,?,?,?,?,?)", (cid, mods, 30, np.zeros(10, np.float32).tobytes(),
                                                                       np.ones(10, np.float32).tobytes(),
                                                                       zlib.compress(q.tobytes())))
    conn.commit()
    conn.close()


def test_chartdb(tmp: Path):
    from taiko_core.chartdb import N_VALUES, ChartDB, IncompatibleDatabase
    from taiko_core.importer import recompute_all

    sdb = ChartDB(tmp / "sr.sqlite", create_meta={"kind": "core", "model_id": "m1"})
    scid = sdb.add_chart({"file_md5": "s" * 32, "beatmap_id": 7, "title": "SR"}, {})
    sdb.put_star_ratings([(scid, 0, 4.25), (scid, 64, 5.5)])
    got_sr = sdb.star_ratings(scid)
    sdb.delete_charts([scid])
    gone_sr = sdb.star_ratings(scid)
    sdb.conn.execute("DROP TABLE star_ratings")                   # a core built before 2026-12-03
    sdb.conn.commit()
    sdb.close()
    old_sr = ChartDB(tmp / "sr.sqlite", readonly=True).star_ratings(scid)
    check(got_sr == {0: 4.25, 64: 5.5} and gone_sr == {} and old_sr == {},
          "chart database: star ratings per mod combination; deleted with the chart; an older database has none")

    rng = np.random.default_rng(2)
    prm = random_params(rng, 700)
    for bits, tol in ((8, 1 / 510), (16, 1 / 131070)):
        db = ChartDB(tmp / f"c{bits}.sqlite", create_meta={"kind": "complementary", "model_id": "m1", "bits": bits})
        cid = db.add_chart({"file_md5": "a" * 32, "artist": "Art", "title": "Tit", "version": "Oni"}, {0: prm}, b"osu")
        p2 = db.variant(cid, 0)
        cols = lambda q: np.concatenate([q.slope_a, q.slope_b, np.c_[q.bias_a], np.c_[q.bias_b]], 1)   # noqa: E731
        x = cols(prm)
        rngs = x.max(0) - x.min(0)
        err = np.abs(cols(p2) - x) / rngs
        check(N_VALUES == 12 and x.shape[1] == 12 and err.max() <= tol * 1.01,
              f"{bits}-bit storage of the 12 values per note: error within (max-min)/{2 * (2**bits - 1)}")
        db.close()
    db = ChartDB(tmp / "c8.sqlite")
    check(db.search("tit oni")[0]["title"] == "Tit" and db.search("a" * 32) and db.osu_bytes(1) == b"osu",
          "chart search by words and by file hash; stored .osu")
    other = ChartDB(tmp / "o.sqlite", create_meta={"kind": "complementary", "model_id": "m1"})
    other.add_chart({"file_md5": "a" * 32}, {0: prm})
    other.add_chart({"file_md5": "b" * 32}, {0: prm, 8: prm})
    other.close()
    added, skipped = db.merge_from(tmp / "o.sqlite")
    check((added, skipped) == (1, 1) and db.count() == 2 and db.mods_of(db.find(file_md5="b" * 32)[0]) == [0, 8],
          "merging a database appends new charts and skips duplicate file hashes")
    bad = ChartDB(tmp / "bad.sqlite", create_meta={"kind": "complementary", "model_id": "other"})
    bad.close()
    try:
        db.merge_from(tmp / "bad.sqlite")
        check(False, "merge refuses a database from another model")
    except IncompatibleDatabase:
        check(True, "merge refuses a database from another model")
    blob = db.conn.execute("SELECT length(data) FROM variants WHERE chart_id = 1").fetchone()[0]
    check(blob <= 700 * 12, f"8-bit storage: {blob:,} bytes for 700 notes x 12 values (<= 1 byte each)")

    # ---- databases of the old accuracy-only model (format 1)
    make_old_format_db(tmp / "old.sqlite")
    try:
        ChartDB(tmp / "old.sqlite", readonly=True)
        refused = False
    except IncompatibleDatabase:
        refused = True
    old = ChartDB(tmp / "old.sqlite", allow_outdated=True)
    try:
        old.put_variants(1, {0: prm})
        put_refused = False
    except IncompatibleDatabase:
        put_refused = True
    check(refused and old.outdated and old.variant(1, 0) is None and put_refused and old.mods_of(1) == [0, 64],
          "old-format database: refused as a base database; as imported charts it opens, but has no usable "
          "values and takes no new ones until recomputed (its mod selection is kept)")
    try:
        db.merge_from(tmp / "old.sqlite")
        check(False, "merge refuses an old-format database")
    except IncompatibleDatabase:
        check(True, "merge refuses an old-format database")

    class StubModel:                                   # computes from the stored .osu like ImporterModel
        model_id, pipeline_version = "new", "p"

        def __init__(self, fail=(), cancel_after=None):
            self.fail, self.calls = set(fail), 0

        def compute_variants(self, raw, name, mods, progress=None):
            self.calls += 1
            if raw in self.fail:
                raise ValueError("unreadable")
            return None, None, {m: random_params(np.random.default_rng(m), 40) for m in mods}

    calls = {"n": 0}
    cancelled = lambda: calls.__setitem__("n", calls["n"] + 1) or calls["n"] > 1        # noqa: E731
    ok, failed = recompute_all(old, StubModel(), cancelled=cancelled)
    check(ok == 1 and old.outdated and old.model_id == "old" and old.variant(1, 0) is None,
          "a cancelled recomputation leaves the old database outdated (it starts over next time)")
    ok, failed = recompute_all(old, StubModel(fail={b"osu-2"}))
    v = old.variant(1, 64)
    check(ok == 1 and failed == 1 and not old.outdated and old.model_id == "new" and v is not None and len(v) == 40
          and old.mods_of(1) == [0, 64] and old.mods_of(2) == [] and old.meta()["format_version"] == "2",
          "recomputing an old-format database upgrades it (mods kept; a chart that fails loses its unreadable values)")
    old.close()
    db.close()

    # ---- ranked charts split into a core (charts) + one variants database per mod pack
    from taiko_core.chartdb import SplitChartDB
    core = ChartDB(tmp / "core.sqlite", create_meta={"kind": "core", "model_id": "m9"})
    nm = ChartDB(tmp / "nm.sqlite", create_meta={"kind": "mods", "mods": 0, "model_id": "m9"})
    hd = ChartDB(tmp / "hd.sqlite", create_meta={"kind": "mods", "mods": 8, "model_id": "m9"})
    for cid in (1, 2, 3):
        core.add_chart({"file_md5": f"{cid}" * 32, "title": f"T{cid}", "beatmap_id": 100 + cid}, {}, chart_id=cid)
        nm.put_variants(cid, {0: prm})
        if cid != 2:
            hd.put_variants(cid, {8: prm})
    core.add_chart({"file_md5": "1" * 32, "title": "T1 again", "beatmap_id": 101}, {}, chart_id=1)   # resume: replaces
    for d_ in (core, nm, hd):
        d_.commit()
        d_.close()
    sp = SplitChartDB(tmp / "core.sqlite", {0: tmp / "nm.sqlite", 8: tmp / "hd.sqlite"})
    check(sp.count() == 3 and sp.chart(1)["title"] == "T1 again" and sp.find(beatmap_id=102) == [2]
          and sp.mods_of(1) == [0, 8] and sp.mods_of(2) == [0] and sp.count_variants(8) == 2
          and sp.count_variants(64) == 0 and sorted(sp.random_chart_ids(8, 10)) == [1, 3]
          and sp.variant(2, 8) is None and len(sp.variant(3, 8)) == 700 and sp.installed_mods() == [0, 8]
          and sp.model_id == "m9",
          "core + mod packs: charts from the core, values from the pack of each mod combination; fixed chart ids replace")
    sp.close()


def test_old_user_data(tmp: Path):
    """A user.db and packages from before the great/ok/miss model."""
    from taiko_core import packages
    from taiko_core.userdata import UserData

    folder = tmp / "olduser"
    folder.mkdir()
    conn = sqlite3.connect(folder / "user.db")
    conn.executescript("""CREATE TABLE plays (play_id INTEGER PRIMARY KEY AUTOINCREMENT, position REAL NOT NULL,
        source TEXT NOT NULL, beatmap_id INTEGER, file_md5 TEXT, mods INTEGER NOT NULL, accuracy REAL NOT NULL,
        played_at TEXT, label TEXT);
        INSERT INTO plays (position, source, beatmap_id, mods, accuracy, label) VALUES (1, 'base', 5, 0, 0.93, 'x');""")
    conn.commit()
    conn.close()
    ud = UserData(folder)
    pl = ud.plays()
    pid = ud.add_play("base", 8, 0.95, beatmap_id=6, misses=2)
    check(len(pl) == 1 and pl[0]["misses"] is None and ud.count_plays_without_misses() == 1
          and ud.plays()[-1]["misses"] == 2, "old user.db: gets a misses column; its plays have no miss count")
    ud.update_play(pl[0]["play_id"], misses=0)
    check(ud.count_plays_without_misses() == 0 and ud.plays()[0]["misses"] == 0, "editing an old play adds its miss count")
    for bad in (-1, 1.5):
        try:
            ud.update_play(pid, misses=bad)
            check(False, f"invalid miss count {bad} refused")
        except ValueError:
            pass
    ud.close()
    check(not packages.is_current_format({"model_id": "x"}) and not packages.is_current_format({"model_format": 2})
          and packages.is_current_format({"model_format": 3}),
          "packages without model_format 3 are of an older app version (old model or single base pack)")
    pkg = tmp / "oldpkg.zip"
    with zipfile.ZipFile(pkg, "w") as z:
        z.writestr("manifest.json", json.dumps({"package": "expansion", "files": {"note_net.npz": {
            "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "size": 0}}}))
        z.writestr("note_net.npz", b"")
    os.environ["OTR_DATA_DIR"] = str(tmp / "olddata")
    try:
        packages.install_zip(pkg)
        check(False, "installing a package of the previous layout is refused")
    except packages.PackageError as e:
        check("older version of the app" in str(e), "installing a package of the previous layout (expansion) is refused")
    old_dirs = tmp / "olddata"
    for kind in ("base", "expansion"):
        (old_dirs / kind).mkdir(parents=True)
        (old_dirs / kind / "x.bin").write_bytes(b"0" * 1000)
    found = packages.obsolete_packages()
    packages.delete_obsolete()
    check(sorted(d.name for d, _ in found) == ["base", "expansion"] and all(sz == 1000 for _, sz in found)
          and packages.obsolete_packages() == [], "old-layout package folders are found and deleted on request")
    check(packages.all_kinds()[0] == "core" and packages.all_kinds()[-1] == "importer" and len(packages.MOD_KINDS) == 36
          and packages.all_kinds()[1:9] == packages.COMMON_KINDS and packages.mod_kind(72) == "mods_HDDT"
          and packages.package_files("mods_HDHRHTFL") == ["variants.sqlite"]
          and packages.package_title("mods_HDHR") == "HDHR charts",
          "package kinds: core, the 36 mod packs (the 8 common ones first), importer")
    del os.environ["OTR_DATA_DIR"]


def test_replace_dir(tmp: Path):
    from taiko_core import packages as P

    root = tmp / "swap"
    dest, new = root / "base", root / ".base_new"
    for d, text in ((dest, "old"), (new, "new")):
        d.mkdir(parents=True)
        (d / "f.txt").write_text(text)
    (root / "base.old").mkdir()                                 # leftover of an earlier failed update
    (root / "base.old" / "junk").write_text("x")
    P.replace_dir(new, dest, "base")
    check((dest / "f.txt").read_text() == "new" and not new.exists() and not list(root.glob("base.old*")),
          "packages: new folder swapped in, old and stale leftovers removed")
    new.mkdir()
    (new / "f.txt").write_text("newer")
    real_rename = Path.rename
    calls = []

    def flaky(self, target):
        if self == new:
            calls.append(1)
            raise PermissionError(5, "Access is denied")
        return real_rename(self, target)

    Path.rename = flaky
    try:
        P.replace_dir(new, dest, "base", attempts=3, delay=0.01)
        err = None
    except P.PackageError as e:
        err = str(e)
    finally:
        Path.rename = real_rename
    check(err is not None and "in use" in err and len(calls) == 3 and (dest / "f.txt").read_text() == "new",
          "packages: a folder that stays locked gives a clear error and keeps the installed version")


def test_ssl_context():
    import builtins
    import ssl

    from taiko_core import packages as P

    ctx = P.ssl_context()
    check(ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname, "downloads: certificates are verified")
    real_import = builtins.__import__

    def no_truststore(name, *a, **k):
        if name == "truststore":
            raise ImportError("simulated")
        return real_import(name, *a, **k)

    builtins.__import__ = no_truststore
    try:
        fallback = P.ssl_context()
    finally:
        builtins.__import__ = real_import
    try:
        import certifi  # noqa: F401
        has_certifi = True
    except ImportError:
        has_certifi = False
    check(fallback.verify_mode == ssl.CERT_REQUIRED and
          (not has_certifi or fallback.cert_store_stats()["x509_ca"] > 0),
          "downloads: without truststore, the certifi root list is used")
    handlers = [h for h in P._opener.handlers if isinstance(h, __import__("urllib.request").request.HTTPSHandler)]
    check(len(handlers) == 1 and handlers[0]._context.verify_mode == ssl.CERT_REQUIRED,
          "downloads: the opener uses that certificate check")
    e = P.urllib.error.URLError(ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed"))
    check("Install.bat" in P._hint(e), "downloads: certificate errors explain what to do")


def test_curve():
    from taiko_core import curve as CV

    k = CV.gaussian_kernel(2)
    check(len(k) == 5 and abs(k.sum() - 1) < 1e-12 and abs(k[1] / k[2] - np.exp(-0.5)) < 1e-12,
          "details curve: Gaussian radius 2 (5 taps, sd 1, like GaussianFilter[data, 2])")
    v = np.array([0.0, 0, 0, 0, 10])
    sm = CV.smooth(v)
    manual_last = (k[0] * 0 + k[1] * 0 + k[2] * 10 + k[3] * 10 + k[4] * 10)
    check(np.allclose(CV.smooth(np.full(7, 0.9)), 0.9) and abs(sm[-1] - manual_last) < 1e-12 and len(sm) == 5,
          "details curve: ends padded by repeating the extreme values")
    h = CV.hue_for_z([-5, -2, 0, 2, 5, 1])
    check(list(h[:5]) == [0, 0, 60, 220, 220] and 60 < h[5] < 220, "details curve: red <= -2 sd, yellow at the mean, blue >= +2 sd, smooth between")
    c = CV.colors([-2, 0, 2])
    check(c[0][0] > 200 and c[0][2] < 30 and c[1][0] > 200 and c[1][1] > 200 and c[2][2] > 200 and c[2][0] < 80,
          "details curve: the colours are red, yellow and blue")


def test_mods():
    from taiko_core.mods import COMMON_MODS, DEFAULT_IMPORT_MODS, MOD_COMBINATIONS, PACK_MODS, mods_label, parse_mods_label

    check([mods_label(m) for m in COMMON_MODS] == ["NM", "HD", "HR", "DT", "HDHR", "HDDT", "HT", "EZ"],
          "common mods: NM HD HR DT HDHR HDDT HT EZ")
    check(len(PACK_MODS) == 36 == len(set(PACK_MODS)) and set(PACK_MODS) == set(MOD_COMBINATIONS)
          and PACK_MODS[:8] == COMMON_MODS and mods_label(PACK_MODS[8]) == "FL" and mods_label(PACK_MODS[-1]) == "HDHRHTFL"
          and all(parse_mods_label(mods_label(m)) == m for m in PACK_MODS),
          "mod packs: all 36 combinations, the common ones first, then by number of mods")
    check(len(DEFAULT_IMPORT_MODS) == 18 and all(not m & 1024 for m in DEFAULT_IMPORT_MODS),
          "default import selection: the 18 combinations without FL")
    check(parse_mods_label("HD+NC") == 72 and parse_mods_label("nm") == 0, "mod label parsing")
    from taiko_core.mods import DT, HD, HT, format_length, played_length
    check([format_length(x) for x in (0, 59.6, 205, 3600, 5194, None)] == ["00:00", "01:00", "03:25", "60:00",
                                                                          "86:34", ""],
          "length shown as mm:ss, minutes past an hour (86:34)")
    check(played_length(180, 0) == 180 and played_length(180, DT | HD) == 120 and played_length(180, HT) == 240,
          "length: DT plays 1.5x faster (180 s -> 2:00), HT 0.75x (180 s -> 4:00)")
    from taiko_core.importer import note_span_seconds
    import numpy as _np
    check(note_span_seconds(_np.array([61000.0, 1000.0, 20000.0])) == 60.0 and note_span_seconds(_np.array([5.0])) == 0.0,
          "imported charts: length = first to last note (breaks in between included)")


# ------------------------------------------------------------------------------ torch-based checks
def test_notenet_vs_torch():
    import torch
    from model import DifficultyModel, ModelConfig
    from taiko_core.notenet import NoteNet

    torch.manual_seed(0)
    cfg = ModelConfig(num_players=3, aa_dim=32, num_layers=3, num_heads=4, ff_mult=2, window=8)
    model = DifficultyModel(cfg).eval()
    tmp = Path(tempfile.mkdtemp())
    params = {k[len("object_subnet."):]: v.numpy() for k, v in model.state_dict().items() if k.startswith("object_subnet.")}
    conf = dict(window=8, num_heads=4, num_layers=3, skill_dim=5, aa_dim=32, object_feature_dim=38, judgments=True)
    np.savez(tmp / "n.npz", config_json=np.array(json.dumps(conf)), **params)
    net = NoteNet(tmp / "n.npz")
    worst = 0
    with torch.no_grad():
        for n in (1, 7, 8, 9, 31, 100):
            x = np.random.default_rng(n).normal(size=(3, n, 38)).astype(np.float32)
            o = model.object_subnet(torch.from_numpy(x))
            for j, prm in enumerate(net.forward(x)):
                for key in ("slope_a", "slope_b", "bias_a", "bias_b"):
                    worst = max(worst, float(np.abs(o[key][j].numpy() - getattr(prm, key)).max()))
    conf.pop("judgments")
    np.savez(tmp / "old.npz", config_json=np.array(json.dumps(conf)), **params)
    from taiko_core.notenet import OutdatedModel
    try:
        NoteNet(tmp / "old.npz")
        old_refused = False
    except OutdatedModel:
        old_refused = True
    shutil.rmtree(tmp)
    check(worst < 1e-4, f"NumPy note subnet == PyTorch, all four outputs (max diff {worst:.1e}; lengths around the "
                        "window size)")
    check(old_refused, "an importer pack of the old accuracy-only model is refused")


def write_dump(dump: Path, bids):
    dump.mkdir(parents=True, exist_ok=True)
    rows = ",".join(f"({b},{100 + b},'Diff (it\\'s) {b}',120,110,5,{4 + b % 3},180.5,1,1,'md5_{b}')" for b in bids)
    (dump / "osu_beatmaps.sql").write_text(
        "CREATE TABLE `osu_beatmaps` (\n  `beatmap_id` int,\n  `beatmapset_id` int,\n  `version` varchar(80),\n"
        "  `total_length` int,\n  `hit_length` int,\n  `diff_drain` float,\n  `diff_overall` float,\n  `bpm` float,\n"
        "  `playmode` int,\n  `approved` int,\n  `checksum` varchar(32),\n  PRIMARY KEY (`beatmap_id`)\n);\n"
        f"INSERT INTO `osu_beatmaps` VALUES {rows};\n", encoding="utf-8")
    srows = ",".join(f"({100 + b},'Artist {b}','Title {b}','Mapper','tag',_binary 'x\\0y',NULL,NULL,'')" for b in bids)
    (dump / "osu_beatmapsets.sql").write_text(
        "CREATE TABLE `osu_beatmapsets` (\n  `beatmapset_id` int,\n  `artist` varchar(80),\n  `title` varchar(80),\n"
        "  `creator` varchar(80),\n  `tags` varchar(80),\n  `body_hash` binary(16),\n  `artist_unicode` varchar(80),\n"
        "  `title_unicode` varchar(80),\n  `source` varchar(80)\n);\n"
        f"INSERT INTO `osu_beatmapsets` VALUES {srows};\n",
        encoding="utf-8")


def write_osu(path: Path, bid: int, first_ms: int, last_ms: int):
    """A minimal taiko .osu: notes from first_ms to last_ms with a long gap (a break) in between."""
    times = [first_ms, first_ms + 500, first_ms + 1000, last_ms - 1000, last_ms - 500, last_ms]
    objs = "\n".join(f"256,192,{t},1,{(i % 2) * 2}" for i, t in enumerate(times))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("osu file format v14\n\n[General]\nMode: 1\n\n[Metadata]\nTitle:T\nArtist:A\nCreator:Mapper\n"
                    f"Version:D\nBeatmapID:{bid}\n\n[Difficulty]\nOverallDifficulty:5\nHPDrainRate:5\n"
                    "SliderMultiplier:1.4\n\n[Events]\n2,30000,60000\n\n[TimingPoints]\n0,500,4,1,0,100,1,0\n\n"
                    f"[HitObjects]\n{objs}\n", encoding="utf-8")


def expected_length(bid: int) -> float:
    return (bid * 1000 + 100_000 + 3_000) / 1000.0         # last - first in write_osu calls below


def test_end_to_end(tmp: Path):
    import test_build_training_data as T
    from taiko_core.mods import PACK_MODS as BASE_MODS

    T.MODS = sorted(set(BASE_MODS))                    # synthetic congregal DB with all 36 mod combinations
    d = tmp / "inputs"
    d.mkdir()
    inp = T.make_inputs(d)
    ckpt, _ = T.make_checkpoint(d / "old_ckpt.pt", CLAUDE / "difficulty_nn")
    import build_training_data as BTD

    BTD.main(["--plays_db", str(d / "plays.sqlite"), "--congregal_db", str(d / "congregals.sqlite"),
              "--old_data_dir", str(inp["old"]), "--out_dir", str(d / "dataset"), "--old_checkpoint", str(ckpt)])
    import build_common as BC
    try:
        BC.load_checkpoint_model(d / "dataset" / "checkpoint_last.pt")
        check(False, "builders refuse a checkpoint with the old accuracy-only head")
    except SystemExit as e:
        check("convert_to_judgments.py" in str(e), "builders refuse a checkpoint with the old accuracy-only head")
    import convert_to_judgments as CJ
    CJ.main(["--checkpoint", str(d / "dataset" / "checkpoint_last.pt"), "--data_dir", str(d / "dataset"),
             "--out", str(d / "judgments_ckpt.pt"), "--sample_notes", "5000"])
    write_dump(d / "dump", range(1, 12))
    for bid in range(1, 12):                         # one file in a subfolder: found by name too
        sub = d / "osu" / ("nested" if bid == 3 else "") / f"{bid}.osu"
        write_osu(sub, bid, 2_000, 2_000 + bid * 1000 + 100_000 + 3_000)
    con = sqlite3.connect(d / "congregals.sqlite")     # beatmap 4 without FL values: left out of the FL pack only
    con.execute("DELETE FROM congregals WHERE beatmap_id = 4 AND mods = 1024")
    con.commit()
    con.close()
    con = sqlite3.connect(d / "plays.sqlite")             # osu!'s star ratings, as plays_db.py stores them
    con.execute("CREATE TABLE IF NOT EXISTS beatmap_difficulty (beatmap_id INTEGER NOT NULL, mods INTEGER NOT NULL, "
                "star_rating REAL NOT NULL, last_update INTEGER, PRIMARY KEY (beatmap_id, mods))")
    con.executemany("INSERT INTO beatmap_difficulty VALUES (?,?,?,?)",
                    [(4, 0, 3.5, None), (4, 64, 4.9, None), (5, 0, 2.25, None), (999, 0, 7.0, None),
                     (4, 8, 3.6, None)])                    # an HD row: not used for the neo ★ scale
    con.commit()
    con.close()
    import make_release as MR
    import release_all as RA

    dist = tmp / "dist"
    RA.DATASET_DIR = d / "dataset"
    RA.CHECKPOINT = d / "judgments_ckpt.pt"
    RA.CONGREGAL_DB = d / "congregals.sqlite"
    RA.PLAYS_DB = d / "plays.sqlite"
    RA.DUMP_DIR = d / "dump"
    RA.OSU_DIR = d / "osu"
    RA.DIST = dist
    RA.REPO = "someone/otr"
    RA.OSU_DIR = tmp / "no_such_osu_folder"
    try:
        RA.main(["--app_version", "0.1.0", "--data_version", "2026.11.1", "--tag", "v1", "--steps", "check"])
        osu_refused = ""
    except SystemExit as e:
        osu_refused = str(e)
    RA.OSU_DIR = d / "osu"
    check("osu_dir" in osu_refused and "--no_lengths" in osu_refused,
          "release_all: the check step stops when osu_dir doesn't exist (the charts would have no length)")

    # safeguards: the plays/congregal databases must be the dataset's, and the plays database needs star ratings
    import contextlib

    def ra_msg(*extra):
        try:
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                RA.main(["--app_version", "0.1.0", "--data_version", "2026.11.1", "--tag", "v1", *extra])
            return "OK " + buf.getvalue()
        except SystemExit as e:
            return str(e)

    other = d / "plays_other.sqlite"
    shutil.copyfile(d / "plays.sqlite", other)
    no_sr = d / "plays_no_sr.sqlite"
    shutil.copyfile(d / "plays.sqlite", no_sr)
    con = sqlite3.connect(no_sr)
    con.execute("DELETE FROM beatmap_difficulty")
    con.commit()
    con.close()
    RA.PLAYS_DB = other
    wrong = ra_msg("--steps", "check")
    allowed = ra_msg("--steps", "check", "--allow_other_inputs")
    base_only = ra_msg("--steps", "base")
    RA.PLAYS_DB = no_sr
    no_ratings = ra_msg("--steps", "check", "--allow_other_inputs")
    no_ratings_ok = ra_msg("--steps", "check", "--allow_other_inputs", "--no_star_ratings")
    RA.PLAYS_DB = d / "plays.sqlite"
    right = ra_msg("--steps", "check")
    check("don't match the dataset" in wrong and str(other) in wrong and "--allow_other_inputs" in wrong
          and allowed.startswith("OK") and "building anyway" in allowed
          and "don't match the dataset" in base_only and not (dist / "base").exists()
          and "has no star ratings" in no_ratings and "--no_star_ratings" in no_ratings
          and no_ratings_ok.startswith("OK") and "building without star ratings" in no_ratings_ok
          and right.startswith("OK") and "plays_db: the same file the dataset was built from" in right
          and "star ratings in the plays database: 5" in right,
          "release_all: stops when plays_db/congregal_db aren't the dataset's files or the plays database has no "
          "star ratings (also with --steps base); --allow_other_inputs / --no_star_ratings override")
    RA.main(["--app_version", "0.1.0", "--data_version", "2026.11.1", "--tag", "v1"])
    snap = json.loads((dist / "work" / "checkpoint_snapshot.json").read_text())
    check((dist / "work" / "checkpoint_snapshot.pt").exists() and snap["step"] == 1234,
          "release_all: checkpoint snapshot taken and checked (step 1234)")
    check((dist / "importer" / "note_net.npz").exists(), "release_all: importer pack built and verified against PyTorch")
    try:
        old_meta = tmp / "old_meta"
        old_meta.mkdir()
        (old_meta / "meta.json").write_text(json.dumps({"num_charts": 1}))
        import build_common as BC
        BC.load_dataset_meta(old_meta)
        check(False, "builders refuse the old dataset format")
    except SystemExit as e:
        check("old dataset" in str(e), "builders refuse the old dataset format (no strainer_formula / time axis)")
    from taiko_core import packages as PK
    from taiko_core.chartdb import ChartDB, SplitChartDB

    man = {k: json.loads((dist / "base" / k / "manifest.json").read_text()) for k in ["core"] + list(PK.MOD_KINDS)}
    im = json.loads((dist / "importer" / "manifest.json").read_text())
    check(len({m["model_id"] for m in man.values()} | {im["model_id"]}) == 1
          and all(m["model_format"] == 3 and m["version"] == "2026.11.1" for m in list(man.values()) + [im])
          and [man[PK.mod_kind(m)]["mods"] for m in BASE_MODS] == list(BASE_MODS)
          and man["core"]["package"] == "core" and im["package"] == "importer"
          and not (dist / "base" / "_work").exists(),
          "base step: a core pack + 36 mod packs (one per combination) and the importer pack, same model id, "
          "model format 3; the work folder is removed when done")
    report = (dist / "base" / "build_report.txt").read_text()
    check(man["mods_FL"]["n_charts"] == 7 and man["mods_HDFL"]["n_charts"] == 8 and man["core"]["n_charts"] == 8
          and "FL 1" in report, "a chart without FL congregal values is only left out of the FL pack (and reported)")
    cdb = SplitChartDB(dist / "base" / "core" / "charts.sqlite",
                       {m: dist / "base" / PK.mod_kind(m) / "variants.sqlite" for m in BASE_MODS})
    info = cdb.chart(cdb.find(beatmap_id=4)[0])
    core_raw = ChartDB(dist / "base" / "core" / "charts.sqlite", readonly=True)
    check(cdb.count() == 8 and info["title"] == "Title 4" and info["version"] == "Diff (it's) 4" and
          cdb.mods_of(info["chart_id"]) == sorted(set(BASE_MODS) - {1024}) and info["status"] == 1
          and core_raw.conn.execute("SELECT COUNT(*) FROM variants").fetchone()[0] == 0,
          "ranked charts: the 8 eligible beatmaps with metadata in the core (no values), their mod combinations "
          "in the packs")
    sr4 = cdb.star_ratings(info["chart_id"])
    sr_total = core_raw.conn.execute("SELECT COUNT(*) FROM star_ratings").fetchone()[0]
    check(sr4 == {0: 3.5, 64: 4.9, 8: 3.6} and sr_total == 4 and "star ratings: 4 values for 2 of 8 charts" in report
          and core_raw.meta().get("star_ratings") == "4",
          "core pack: osu!'s star ratings (beatmap_difficulty of the plays database) per chart and mod combination; "
          "beatmaps that aren't charts are left out")
    # the neo ★ scale: q98 of the 3 ranked chart/mod pairs with a star rating and no visual mods
    from taiko_core.quantiles import QuantileTable as _QT
    from taiko_core.starscale import StarScale, chart_q98

    sc_path = dist / "base" / "core" / "star_scale.json"
    scale = StarScale.load(sc_path)
    qt_core = _QT.from_json((dist / "base" / "core" / "skill_quantiles.json").read_text())
    cid5 = cdb.find(beatmap_id=5)[0]
    q98s = sorted(chart_q98(cdb.variant(c, m), qt_core) for c, m in ((info["chart_id"], 0), (info["chart_id"], 64),
                                                                        (cid5, 0)))
    check(scale is not None and scale.meta.get("n_pairs") == 3 and "star_scale.json" in man["core"]["files"]
          and np.isclose(scale.table.values[0, 0], q98s[0]) and np.isclose(scale.table.values[0, -1], q98s[-1])
          and scale.table.values[1, 0] == 2.25 and scale.table.values[1, -1] == 4.9
          and np.isclose(scale.neo_star(q98s[0]), 2.25) and np.isclose(scale.neo_star(q98s[-1]), 4.9)
          and "star scale (basis: 98% of the notes hit): 3 chart/mod pairs" in report,
          "core pack: star_scale.json from the balanced 98%-hit quantiles of the ranked chart/mod pairs with an osu! "
          "star rating (HD left out), sorted against the star ratings")
    core_raw.close()
    lens = {r["beatmap_id"]: r["length_s"] for r in cdb.search("", 100)}
    check(all(abs(lens[b] - expected_length(b)) < 1e-6 for b in lens) and 3 in lens,
          "base charts: length = first to last note (breaks included) from the .osu files, nested ones too")
    import build_base_package as BBP
    of = BBP.OsuFiles(d / "osu")
    check(of.path(4) == d / "osu" / "4.osu" and of.path(3) == d / "osu" / "nested" / "3.osu" and of.path(99) is None
          and BBP.OsuFiles(None).path(4) is None, "base build: .osu files found by beatmap ID, missing ones give no length")
    qj = json.loads((dist / "base" / "core" / "skill_quantiles.json").read_text())
    check(len(qj["values"]) == 5 and len(qj["values"][0]) == 1000 and qj["meta"]["n_samples"] > 100,
          "skill quantile table: 5 dimensions x 1000 keypoints from the plays")

    # ---- interrupted base build: resumes where it stopped, same result as an uninterrupted one
    snap_ckpt = dist / "work" / "checkpoint_snapshot.pt"
    bargs = ["--checkpoint", str(snap_ckpt), "--dataset_dir", str(d / "dataset"), "--congregal_db",
             str(d / "congregals.sqlite"), "--plays_db", str(d / "plays.sqlite"), "--dump_dir", str(d / "dump"),
             "--osu_dir", str(d / "osu"), "--version", "2026.11.1", "--out", str(tmp / "resumed")]
    real_span, calls = BBP.note_span, {"n": 0}

    def flaky_span(path):
        calls["n"] += 1
        if calls["n"] == 4:
            raise KeyboardInterrupt
        return real_span(path)

    BBP.note_span = flaky_span
    try:
        BBP.main(bargs)
        interrupted = False
    except SystemExit as e:
        interrupted = "Run the same command again" in str(e)
    finally:
        BBP.note_span = real_span
    work = tmp / "resumed" / "_work"
    part = ChartDB(work / "core.sqlite", readonly=True)
    n_saved = part.count()
    part.close()
    try:
        BBP.main(bargs[:-4] + ["--version", "2026.11.2", "--out", str(tmp / "resumed")])
        other_refused = False
    except SystemExit as e:
        other_refused = "--restart" in str(e)
    out_lines = io.StringIO()
    import contextlib
    with contextlib.redirect_stdout(out_lines):
        BBP.main(bargs)
    resumed_log = out_lines.getvalue()
    same = True
    res_db = SplitChartDB(tmp / "resumed" / "core" / "charts.sqlite",
                          {m: tmp / "resumed" / PK.mod_kind(m) / "variants.sqlite" for m in BASE_MODS})
    for r in cdb.search("", 100):
        r2 = res_db.chart(r["chart_id"])
        same &= r2 is not None and r2["beatmap_id"] == r["beatmap_id"] and r2["title"] == r["title"]
        for m in BASE_MODS:
            v1, v2 = cdb.variant(r["chart_id"], m), res_db.variant(r["chart_id"], m)
            if v1 is None:
                same &= v2 is None
                continue
            same &= v2 is not None and all(np.array_equal(getattr(v1, k), getattr(v2, k))
                                           for k in ("slope_a", "slope_b", "bias_a", "bias_b"))
    check(interrupted and n_saved == 3 and other_refused and "5 to compute" in resumed_log
          and "3 already done" in resumed_log and same and res_db.count() == 8 and not work.exists(),
          "base build interrupted after 3 charts: they're kept; another --version is refused (needs --restart); "
          "the same command finishes the other 5 and gives exactly the same packages")
    res_db.close()
    cdb.close()
    with contextlib.redirect_stdout(io.StringIO()) as again:
        BBP.main(bargs)
    check("nothing to do" in again.getvalue(), "running a finished build again does nothing")

    # ---- chart lengths: a wrong --osu_dir stops the build before computing; --redo_core adds them later
    def build_msg(argv):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                BBP.main(argv)
            return ""
        except SystemExit as e:
            return str(e)

    base_args = bargs[:bargs.index("--osu_dir")] + bargs[bargs.index("--osu_dir") + 2:]
    nowhere = build_msg(base_args[:-2] + ["--out", str(tmp / "noosu1"), "--osu_dir", str(tmp / "nope")])
    unset = build_msg(base_args[:-2] + ["--out", str(tmp / "noosu2")])
    few = tmp / "few_osu"
    few.mkdir()
    shutil.copy(d / "osu" / "4.osu", few / "4.osu")
    sparse = build_msg(base_args[:-2] + ["--out", str(tmp / "noosu3"), "--osu_dir", str(few)])
    check("doesn't exist" in nowhere and "--no_lengths" in nowhere and "no --osu_dir" in unset
          and "only 1 of 8 sampled charts have a .osu file" in sparse and "4.osu" not in sparse.split("e.g.")[1]
          and not any((tmp / f"noosu{i}" / "core").exists() or list((tmp / f"noosu{i}").glob("mods_*"))
                      for i in (1, 2, 3)),
          "base build: a missing or wrong --osu_dir stops it before anything is computed, saying why")
    res_dir = tmp / "resumed"
    mod_stamp = {k.name: (k / "manifest.json").stat().st_mtime_ns for k in res_dir.glob("mods_*")}
    lens_before = {r["beatmap_id"]: r["length_s"] for r in ChartDB(res_dir / "core" / "charts.sqlite",
                                                                   readonly=True).search("", 100)}
    with contextlib.redirect_stdout(io.StringIO()) as nl:
        BBP.main(base_args + ["--no_lengths", "--redo_core"])
    blank = ChartDB(res_dir / "core" / "charts.sqlite", readonly=True)
    no_lens = [r["length_s"] for r in blank.search("", 100)]
    blank.close()
    with contextlib.redirect_stdout(io.StringIO()) as rc:
        BBP.main(bargs + ["--redo_core"])
    again_db = ChartDB(res_dir / "core" / "charts.sqlite", readonly=True)
    lens_after = {r["beatmap_id"]: r["length_s"] for r in again_db.search("", 100)}
    again_db.close()
    check(all(v is None for v in no_lens) and len(no_lens) == 8 and lens_after == lens_before
          and all(v is not None for v in lens_after.values())
          and "already finished: 36 of 36" in rc.getvalue() and "lengths (first to last note) from .osu files: 8 of 8"
          in rc.getvalue() and mod_stamp == {k.name: (k / "manifest.json").stat().st_mtime_ns
                                             for k in res_dir.glob("mods_*")},
          "--redo_core remakes only the core (here: without, then with the lengths); the mod packs aren't touched")
    # a finished core with a star scale of the older kind (98% accuracy) is remade without --redo_core
    sc_file = res_dir / "core" / "star_scale.json"
    new_scale = sc_file.read_text(encoding="utf-8")
    old = json.loads(new_scale)
    old["meta"] = {k: v for k, v in old["meta"].items() if k not in ("basis", "target_hit_rate")}
    old["meta"]["target_accuracy"] = 0.98
    sc_file.write_text(json.dumps(old), encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()) as st:
        BBP.main(bargs)
    check("is of an older kind" in st.getvalue() and "already finished: 36 of 36" in st.getvalue()
          and sc_file.read_text(encoding="utf-8") == new_scale
          and mod_stamp == {k.name: (k / "manifest.json").stat().st_mtime_ns for k in res_dir.glob("mods_*")},
          "a finished core whose star scale is of the older kind is remade by the same command (the mod packs "
          "aren't touched) and gets the same scale as a fresh build")

    # ---- interrupted while writing the packages: finished packs are kept, their work files deleted
    out2 = tmp / "resumed2"
    bargs2 = bargs[:-2] + ["--out", str(out2)]
    real_wm, wcalls = BBP.C.write_manifest, {"n": 0}

    def flaky_manifest(*a, **k):
        wcalls["n"] += 1
        if wcalls["n"] == 5:
            raise KeyboardInterrupt
        return real_wm(*a, **k)

    BBP.C.write_manifest = flaky_manifest
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            BBP.main(bargs2)
        stopped = False
    except KeyboardInterrupt:
        stopped = True
    finally:
        BBP.C.write_manifest = real_wm
    work2 = out2 / "_work"
    kept = sorted(p.name for p in work2.glob("mods_*.sqlite"))
    with contextlib.redirect_stdout(io.StringIO()) as log2:
        BBP.main(bargs2)
    same2 = True
    for m in (0, 24, 1024, 1304):                       # NM, HDHR (written before / at the stop), FL, HDHRHTFL
        k = PK.mod_kind(m)
        db1 = ChartDB(tmp / "resumed" / k / "variants.sqlite", readonly=True)
        db2 = ChartDB(out2 / k / "variants.sqlite", readonly=True)
        same2 &= db1.variant_chart_ids(m) == db2.variant_chart_ids(m) and all(
            np.array_equal(getattr(db1.variant(c, m), f), getattr(db2.variant(c, m), f))
            for c in db1.variant_chart_ids(m) for f in ("slope_a", "slope_b", "bias_a", "bias_b"))
        db1.close()
        db2.close()
    check(stopped and len(kept) == 32 and "mods_NM.sqlite" not in kept and "mods_EZ.sqlite" in kept
          and "already finished: 4 of 36" in log2.getvalue() and "0 to compute" in log2.getvalue()
          and same2 and not work2.exists(),
          "interrupted after writing 4 mod packs: their work files are gone (disk space), the rerun keeps them, "
          "computes nothing again and writes the same packages")
    (dist / "base" / "_work").mkdir()
    (dist / "base" / "_work" / "state.json").write_text("{}")
    before = snap_ckpt.stat().st_mtime_ns
    with contextlib.redirect_stdout(io.StringIO()) as snap_out:
        RA.step_snapshot(type("A", (), {"fresh": False})())
    check(snap_ckpt.stat().st_mtime_ns == before and "keeping the checkpoint snapshot" in snap_out.getvalue(),
          "release_all: with an unfinished base build, the snapshot step keeps the snapshot it was started with")
    shutil.rmtree(dist / "base" / "_work")

    rel_full = dist / "release"
    notes = (rel_full / "release_notes.md").read_text(encoding="utf-8")
    check("chart data and statistics derived from osu! data (data.ppy.sh)" in notes and "Install.bat" in notes,
          "release: release notes with install steps and the data credit")
    with zipfile.ZipFile(rel_full / "osu-taiko-recommender-0.1.0.zip") as z:
        names = z.namelist()
        cfg = json.loads(z.read("osu!taiko recommender/app/config.json"))
        scripts = [z.read(n) for n in names if n.lower().endswith((".bat", ".ps1"))]
    check(len(scripts) >= 2 and all(b.count(b"\n") == b.count(b"\r\n") > 0 for b in scripts),
          "release: Windows scripts in the app zip have CRLF line endings")
    check("osu!taiko recommender/app/assets/icon.ico" in names and "osu!taiko recommender/app/assets/icon.png" in names,
          "release: app zip includes the icon")
    check("osu!taiko recommender/Install.bat" in names and "osu!taiko recommender/app/main.py" in names and
          cfg["github_repo"] == "someone/otr" and not any("__pycache__" in n for n in names),
          "release: app zip 'osu!taiko recommender/' with Install.bat and the configured repo")
    out_release = io.StringIO()
    import contextlib as _ctx
    with _ctx.redirect_stdout(out_release):
        MR.main(["--repo", "someone/otr", "--tag", "v1", "--app_version", "0.1.0", "--base", str(dist / "base"),
                 "--importer", str(dist / "importer"), "--out", str(dist / "release_split"), "--part_mb", "1"])
    rel = dist / "release_split"
    versions = json.loads((rel / "versions.json").read_text())
    pc_lines = [x for x in out_release.getvalue().splitlines() if x.startswith("privacy check:")]
    check(pc_lines and "38 unchanged since they were last found clean, skipped" in pc_lines[-1],
          "release: the privacy check skips package files it found clean before (cache kept across processes)")
    pk = versions["packages"]
    check(versions["format"] == 2 and list(pk) == PK.all_kinds() and len(pk["core"]["parts"]) >= 1
          and pk["mods_HDDT"]["parts"][0]["url"].startswith("https://github.com/someone/otr/releases/download/v1/taiko_mods_HDDT_")
          and PK.remote_packages(versions).keys() == pk.keys(),
          "release: versions.json lists the core, 36 mod packs and the importer, with download URLs (split parts)")
    files = sorted(rel.iterdir())
    normal = MR.gh_instructions(rel, "someone/otr", "v1", "0.1.0", files)
    draft = MR.gh_instructions(rel, "someone/otr", "v1", "0.1.0", files, draft=True)
    create = next(x for x in draft.splitlines() if "gh release create" in x)
    create_n = next(x for x in normal.splitlines() if "gh release create" in x)
    check("--latest ^" in create_n and "--draft" not in create_n and "--draft=false" not in normal and "--draft ^" in create and "--latest" not in create
          and "set OTR_TEST_RELEASE=v1" in draft and "gh release edit v1 --repo someone/otr --draft=false --latest" in draft
          and draft.index("gh release create") < draft.index("commit and push") < draft.index("--draft=false"),
          "release --draft: create a draft, test with OTR_TEST_RELEASE, push the code, then publish it as latest")
    return d, rel, versions


def join_parts(rel: Path, entry) -> Path:
    out = rel / "joined.zip"
    with open(out, "wb") as f:
        for p in entry["parts"]:
            f.write((rel / p["url"].rsplit("/", 1)[1]).read_bytes())
    return out


def possible_accuracy(state, ref, target: float, misses: int = 0) -> float:
    """An accuracy near `target` that a play with `misses` misses can really have on the chart."""
    n = state.note_count(ref)
    ok = min(max(round(2 * (n - misses - target * n)), 0), n - misses)
    return (n - misses - ok / 2) / n


def chart_label_of(state, ref) -> str:
    from taiko_core.app_state import chart_label

    return chart_label(state.chart_info(ref))


def test_app_state(tmp: Path, rel: Path, versions: dict):
    os.environ["OTR_DATA_DIR"] = str(tmp / "appdata")
    from taiko_core import packages
    from taiko_core.app_state import AppState, ChartRef
    from taiko_core.importer import import_files

    pk = versions["packages"]
    for kind in [k for k in pk if k != "mods_EZ"]:                  # all but one mod pack
        packages.install_zip(join_parts(rel, pk[kind]))             # kind read from the zip
    state = AppState()
    check(state.has_base and state.has_importer and state.user.current_skill() is None
          and state.installed_base_mods == sorted(m for m in packages.MOD_KINDS.values() if m != 2)
          and state.count_variants(2) == 0 and state.count_variants(72) == 8,
          "app: core + 7 mod packs + importer installed (EZ not): EZ has no charts, the others do; "
          "no skill estimate yet (the GUI asks for the pp rank)")
    packages.install_zip(join_parts(rel, pk["mods_EZ"]), "mods_EZ")
    state.reload()
    check(state.count_variants(2) == 8 and 2 in state.installed_base_mods, "installing the EZ pack adds EZ")
    man_ez = json.loads((packages.package_dir("mods_EZ") / "manifest.json").read_text())
    man_ez["version"] = "1999.1.1"
    (packages.package_dir("mods_EZ") / "manifest.json").write_text(json.dumps(man_ez))
    state.reload()
    check(2 not in state.installed_base_mods and "mods_EZ" in state.unusable_mod_packs,
          "a mod pack from another build than the core is not used (and reported)")
    man_ez["version"] = state.core_manifest["version"]
    (packages.package_dir("mods_EZ") / "manifest.json").write_text(json.dumps(man_ez))
    state.reload()
    s0 = state.set_skill_from_rank(10_000)
    check(np.allclose(state.current_skill()["quantiles"], 0.3, atol=1e-6), "rank 10,000 -> every skill at quantile 0.3")
    res = state.recommend({"K": 30, "S": 5, "priority": 1, "target": 0.97, "mods": 0, "acc_min": 0.96, "acc_max": 0.98})
    recs = res["charts"]
    fits = [r["fiterror"] for r in recs]
    exp0 = state.expected(recs[0]["ref"], 0)
    check(all(0 <= r["expected_misses"] <= r["n_notes"] for r in recs) and exp0 is not None
          and abs(exp0[0] - recs[0]["expected"]) < 1e-12 and abs(exp0[1] - recs[0]["expected_misses"]) < 1e-9,
          "recommendations carry the expected misses (0 .. note count), same as state.expected()")
    check(len(recs) == 5 and all(0 <= r["expected"] <= 1 for r in recs) and fits == sorted(fits) and
          all(len(r["priorities"]) == 5 and min(r["priorities"]) > 0 for r in recs) and
          all(r["mods"] == 0 for r in recs), "recommendations: S lowest fit errors, NM only, 5 priorities each")
    hd = state.recommend({"K": 1000, "S": 3, "priority": None, "target": 0.9, "mods": 72})
    check(hd["candidates"] == hd["available"] and all(r["mods_label"] == "HDDT" for r in hd["charts"]),
          "recommendations: HD+DT searches only HDDT charts (K capped at what's available)")
    saved = {"K": 777, "S": 7, "priority": 2, "target": 0.955, "mods": 24, "acc_min": None, "acc_max": 0.99,
             "fc_min": 0.25, "fc_max": None, "ss_min": None, "ss_max": 0.5}
    state.save_recommendation_settings(saved)
    st2 = AppState()
    check(st2.recommendation_settings() == saved, "recommendation settings (with the search ranges) are remembered")
    st2.user.set("recommendation", {"K": 5, "S": 3, "priority": None, "target": 0.95, "mods": 0})   # older version
    old_st = st2.recommendation_settings()
    check(abs(old_st["acc_min"] - 0.94) < 1e-9 and abs(old_st["acc_max"] - 0.96) < 1e-9 and old_st["fc_min"] is None,
          "settings saved by an older version keep their behaviour: expected accuracy within target ± 1%")
    st2.save_recommendation_settings({"K": 1000, "S": 10, "priority": None, "target": 0.97, "mods": 0})
    from taiko_core.app_state import DEFAULT_REC_SETTINGS, validate_rec_settings
    check(st2.recommendation_settings() == DEFAULT_REC_SETTINGS and DEFAULT_REC_SETTINGS["acc_min"] == 0.96
          and DEFAULT_REC_SETTINGS["acc_max"] == 0.98 and DEFAULT_REC_SETTINGS["fc_min"] is None,
          "default ranges: expected accuracy 96%-98% around the 97% target; FC and SS not used")
    st2.close()
    reasons = []
    none_set = {k: None for k in ("acc_min", "acc_max", "fc_min", "fc_max", "ss_min", "ss_max")}
    for bad in ({"target": 1.0}, {"target": 0.0}, {"mods": 18}, {"target": None}, none_set,
                {"fc_min": 0.6, "fc_max": 0.5}, {"ss_max": 1.5}):
        try:
            state.save_recommendation_settings(bad)
            check(False, f"invalid settings rejected: {bad}")
        except ValueError as e:
            reasons.append(str(e))
    check(len(reasons) == 7 and "target accuracy" in reasons[3] and "at least one search range" in reasons[4]
          and "minimum is above its maximum" in reasons[5] and "between 0% and 100%" in reasons[6],
          "settings need a target and at least one range bound; min <= max; limits within 0-100%")
    outside = []
    for bad in ({"target": 0.99}, {"target": 0.955}, {"target": 0.95, "acc_min": 0.96, "acc_max": None},
                {"target": 0.985, "acc_min": None, "acc_max": 0.98}):
        try:
            state.save_recommendation_settings(dict(DEFAULT_REC_SETTINGS, **bad))
            outside.append("")
        except ValueError as e:
            outside.append(str(e))
    edge_ok = [validate_rec_settings(dict(DEFAULT_REC_SETTINGS, **good))["target"] for good in
               ({"target": 0.96}, {"target": 0.98}, {"target": 0.999, "acc_max": None},
                {"target": 0.5, "acc_min": None, "acc_max": None, "fc_min": 0.1})]
    check(all("must be inside the expected accuracy range" in x for x in outside)
          and "(99.00%)" in outside[0] and "96.00% to 98.00%" in outside[0] and "at least 96.00%" in outside[2]
          and "at most 98.00%" in outside[3] and edge_ok == [0.96, 0.98, 0.999, 0.5],
          "the target must be inside the expected-accuracy range (bounds included; a blank bound or an unused "
          "range doesn't limit it)")
    fc_only = dict(none_set, fc_min=0.0, fc_max=1.0)
    res_fc = state.recommend(dict(fc_only, K=30, S=5, target=0.97, mods=0, priority=None))
    r0 = res_fc["charts"][0]
    st_r0 = state.variant(r0["ref"], 0).stats(state.current_skill()["skill"])
    check(res_fc["in_window"] == res_fc["candidates"] and abs(r0["fc"] - st_r0["fc"]) < 1e-15
          and abs(r0["ss"] - st_r0["ss"]) < 1e-15 and r0["in_range"] == {"fc": True},
          "FC range only (0-100%): every chart is inside; rows carry the FC and SS probabilities")
    tight = state.recommend(dict(none_set, fc_min=min(r["fc"] for r in res_fc["charts"]) + 1e-9, K=30, S=8,
                                 target=0.97, mods=0, priority=None))
    flags = [r["in_range"]["fc"] for r in tight["charts"]]
    check(flags == sorted(flags, reverse=True) and not all(flags),
          "an FC minimum: charts inside the range come first, those below are marked")
    from taiko_core.skill import ImpossiblePlay
    n0 = state.note_count(recs[0]["ref"])
    try:
        state.record_plays([(recs[1]["ref"], 0, possible_accuracy(state, recs[1]["ref"], 0.9), 0),
                            (recs[0]["ref"], 0, 1.0, 1)])
        check(False, "an impossible accuracy / miss count is refused")
    except ImpossiblePlay as e:
        check(state.user.count_plays() == 0 and recs[0]["label"] in str(e) and "(every other note great)" in str(e),
              f"an impossible accuracy / miss count is refused, naming the chart; nothing recorded ({e})")
    g, o, m = state.check_play(recs[0]["ref"], possible_accuracy(state, recs[0]["ref"], 0.95, 2), 2)
    check(m == 2 and g + o + m == n0, f"judgments from accuracy and misses: {g}/{o}/{m} of {n0} notes")
    state.user.add_play("base", 0, 0.5, beatmap_id=state.chart_info(recs[0]["ref"])["beatmap_id"], label="old")
    state.record_plays([(r["ref"], r["mods"], possible_accuracy(state, r["ref"], 0.97, 1), 1) for r in recs])
    info = state.update_skill()
    check(info["plays"] == 5 and info["no_misses"] == 1 and not np.allclose(info["skill"], s0),
          "skill updated from the recorded plays; a play without a miss count is left out (and counted)")
    order = [p["label"] for p in state.user.recent_plays(10)]
    check(order == ["old"] + [r["label"] for r in recs], "plays are stored in table order (last row = most recent)")
    old_id = state.user.plays()[0]["play_id"]
    state.user.update_play(old_id, accuracy=possible_accuracy(state, recs[0]["ref"], 0.9, 3), misses=3)
    info_b = state.update_skill()
    check(info_b["plays"] == 6 and info_b["no_misses"] == 0, "adding the miss count to an old play makes it count")
    det = state.chart_details(recs[0]["ref"], 0, 0.97, criteria={"acc": (0.96, 0.98), "fc": (0.999999, None),
                                                                  "ss": (None, None)})
    nm = next(r for r in det["rows"] if r["mods"] == 0)
    exp0 = state.expected(recs[0]["ref"], 0)                    # with the updated skill
    check(len(det["per_note_miss"]) == n0 and abs(det["per_note_miss"].sum() - exp0[1]) < 1e-9
          and abs(nm["expected_misses"] - exp0[1]) < 1e-9 and np.all((det["per_note_miss"] >= 0) & (det["per_note_miss"] <= 1)),
          "chart details: miss chance per note (sums to the expected misses) and expected misses per mod combination")
    check(all("fc" in r and "ss" in r and set(r["in_range"]) == {"acc", "fc"} for r in det["rows"])
          and nm["in_range"]["fc"] == (nm["fc"] >= 0.999999) and det["criteria"]["fc"] == (0.999999, None),
          "chart details: FC and SS probability per mod combination, checked against the search ranges")
    # Unicode metadata (display only)
    info0 = dict(state.chart_info(recs[0]["ref"]), artist_unicode="アーティスト", title_unicode="")
    plain = state.label(info0)
    state.set_prefer_unicode(True)
    uni = state.label(info0)
    hdr = state.details_header(info0, 72)
    state.set_prefer_unicode(False)
    check(plain.startswith(info0["artist"] + " - " + info0["title"]) and uni.startswith("アーティスト - " + info0["title"])
          and hdr.startswith("アーティスト - ") and hdr.endswith("+ HDDT") and state.label(info0) == plain,
          "prefer Unicode: artist/title shown in Unicode where the chart has it (an empty one falls back)")
    state.save_recommendation_settings({"K": 1000, "S": 10, "priority": None, "target": 0.97, "mods": 0})

    # importing real .osu / .osz files with the importer pack
    taiko = OSU_DIR / "3343408.osu"
    mania = OSU_DIR / "1159137.osu"
    if taiko.exists() and mania.exists():
        std = tmp / "std.osu"
        std.write_bytes(taiko.read_bytes().replace(b"Mode: 1", b"Mode: 0"))
        osz_mixed = tmp / "mixed.osz"
        with zipfile.ZipFile(osz_mixed, "w") as z:
            z.write(taiko, "a.osu")
            z.write(std, "b.osu")
        osz_std = tmp / "std_only.osz"
        with zipfile.ZipFile(osz_std, "w") as z:
            z.write(std, "b.osu")
        db = state.ensure_comp()
        model = state.model()
        summ = import_files([taiko, mania, std, osz_mixed, osz_std], db, model, [0, 8, 64])
        msgs = {r.source: (r.status, r.message) for r in summ.results}
        check(summ.added == 1 and db.count() == 1, "import: the taiko chart is added once")
        check(msgs.get("1159137.osu", ("", ""))[1] == "this is not a taiko chart", "import: a mania chart is rejected")
        check(msgs.get("std.osu", ("", ""))[1] == "autoconverts are not implemented yet, sorry!",
              "import: an osu!standard chart gets the autoconvert message")
        check(msgs.get("std_only.osz", ("", ""))[1] == "autoconverts are not implemented yet, sorry!" and
              "mixed.osz" not in msgs and msgs.get("mixed.osz / a.osu", ("", ""))[0] == "duplicate",
              "import: .osz messages only when no taiko chart inside; duplicates by file hash skipped")
        state.reload()
        comp_refs = [r for r, i in state.search("chaosmaid") if r.source == "comp"]
        check(state.comp_valid and comp_refs and state.db("comp").mods_of(comp_refs[0].chart_id) == [0, 8, 64],
              "imported chart is searchable and usable (same model id)")
        state.record_plays([(comp_refs[0], 64, possible_accuracy(state, comp_refs[0], 0.9, 4), 4)])
        info2 = state.update_skill()
        check(info2["plays"] == 7 and info2["missing"] == 0, "skill estimation uses imported charts too")
        q = state.quantiles_needed(comp_refs[0], 0, [2, 1, 1, 1, 1], 0.95)
        check(q is not None and abs(q[0] - 2 * q[1]) < 1e-9, "quantiles needed for 95% along [2,1,1,1,1]")
    else:
        print("(skipping .osu import checks: set TAIKO_TEST_OSU_DIR)")
    state.close()
    return tmp / "appdata"


def test_privacy(tmp: Path):
    import sqlite3 as _sq

    import make_release as MR
    import privacy_check as PC

    secret = "SecretUserName"
    at, colon = chr(64), chr(58)                       # built at runtime: the test source itself stays clean
    drive_path = "I" + colon + "\\Some Drive\\folder"
    mail = "someone" + at + "example.com"
    root = tmp / "privacy"
    src = root / "src"
    (src / "app").mkdir(parents=True)
    (src / "app" / "ok.py").write_text("x = 1  # nothing private\n")
    (src / "README.md").write_text("install with <your folder>\\Install.bat\n")
    (src / "dist").mkdir()
    (src / "dist" / "leak.txt").write_text(secret)                        # ignored folder
    check(PC.check(None, [], src, strings=[secret]) == [], "privacy: a clean source tree passes")
    (src / "app" / "bad.py").write_text(f'DATA = r"{drive_path}"\nMAIL = "{mail}"\n')
    (src / "notes.md").write_text(f"made by {secret}\n")
    found = PC.check(None, [], src, strings=[secret])
    check(any("absolute Windows path" in f for f in found) and any("e-mail" in f for f in found) and
          any("notes.md" in f and "private string" in f for f in found) and not any("dist/" in f for f in found),
          "privacy: drive paths, e-mail addresses and private strings in source are found (ignored folders skipped)")

    pkg = root / "pkg"
    pkg.mkdir()
    db = _sq.connect(pkg / "charts.sqlite")
    db.execute("CREATE TABLE meta (key TEXT, value TEXT)")
    db.execute("INSERT INTO meta VALUES ('built_by', ?)", (f"C:/Users/{secret}/x",))
    db.commit()
    db.close()
    np.savez(pkg / "note_net.npz", config_json=np.array(json.dumps({"path": f"D:/{secret}/data"})))
    (pkg / "manifest.json").write_text(json.dumps({"files": {"charts.sqlite": {}, "note_net.npz": {}}}))
    found = PC.check(None, [pkg], None, strings=[secret])
    check(any("charts.sqlite" in f for f in found) and any("note_net.npz" in f for f in found),
          "privacy: private strings inside the chart database and the weights (.npz, UTF-32) are found")
    # faster binary scan (2026-12-01): minimal needles, chunk boundaries, parallel workers, cache
    needles = PC.binary_needles(["Secret", "SecretUserName", "C" + colon + "\\Users\\SecretUserName\\x", "AnotherOne7"])
    check(sorted(needles) == sorted({w.encode(e).lower() for w in ("secretusername", "anotherone7")
                                     for e in ("utf-8", "utf-16-le", "utf-32-le")}),
          "privacy: binary needles skip strings under 7 characters and strings that contain another needle")
    rnd = np.random.default_rng(5).integers(0, 256, 300_000, dtype=np.uint8).tobytes()
    hits = []
    for enc in ("utf-8", "utf-16-le", "utf-32-le"):
        nd = "sEcReTuSeRnAmE".encode(enc)
        pos = 65_536 - 3                                    # across a chunk boundary
        blob = rnd[:pos] + nd + rnd[pos:]
        hits.append(PC.scan_stream(io.BytesIO(blob), needles, chunk=65_536) == pos)
    check(all(hits) and PC.scan_stream(io.BytesIO(rnd), needles, chunk=65_536) is None,
          "privacy: a private string in any case and encoding is found, also across a chunk boundary")
    many = root / "many"
    for i in range(5):
        (many / f"p{i}").mkdir(parents=True)
        (many / f"p{i}" / "variants.sqlite").write_bytes(rnd if i != 3 else rnd[:1000] + secret.encode("utf-16-le") + rnd)
        (many / f"p{i}" / "manifest.json").write_text(json.dumps({"files": {"variants.sqlite": {}}}))
    dirs = [many / f"p{i}" for i in range(5)]
    old_min = PC.PARALLEL_MIN_BYTES
    PC.PARALLEL_MIN_BYTES = 0                               # use worker processes even for this little data
    try:
        par = PC.check(None, dirs, None, strings=[secret], workers=2)
    finally:
        PC.PARALLEL_MIN_BYTES = old_min
    check(len(par) == 1 and "p3/variants.sqlite" in par[0] and "1,000" in par[0],
          "privacy: package files scanned in parallel worker processes; the leak is reported with its file and offset")
    cache = root / "cache.json"
    first = PC.check(None, dirs, None, strings=[secret], cache_path=cache)
    entries = json.loads(cache.read_text())["files"]
    (many / "p3" / "variants.sqlite").write_bytes(rnd)                  # fixed: changed file, scanned again
    second = PC.check(None, dirs, None, strings=[secret], cache_path=cache)
    (many / "p1" / "variants.sqlite").write_bytes(rnd[:50] + secret.encode() + rnd)      # new leak: found
    third = PC.check(None, dirs, None, strings=[secret], cache_path=cache)
    seen_paths = []
    real_job = PC._scan_file_job
    PC._scan_file_job = lambda job: (seen_paths.append(job[0]), real_job(job))[1]
    try:
        fourth = PC.check(None, dirs, None, strings=[secret], cache_path=cache)
        other_rules = PC.check(None, dirs, None, strings=[secret, "AnotherSecret"], cache_path=cache)
    finally:
        PC._scan_file_job = real_job
    check(len(first) == 1 and len(entries) == 4 and second == [] and len(third) == 1 and "p1/" in third[0]
          and len(fourth) == 1 and seen_paths[:1] == [str(many / "p1" / "variants.sqlite")] and len(seen_paths) == 1 + 5
          and len(other_rules) == 1 and secret not in cache.read_text(),
          "privacy cache: only files found clean are remembered; a changed file is scanned again; unchanged clean "
          "files are skipped; other private strings mean a full scan; the cache holds no private strings")
    rel = root / "rel"
    rel.mkdir()
    with zipfile.ZipFile(rel / "osu-taiko-recommender-0.1.0.zip", "w") as z:
        z.writestr("osu!taiko recommender/app/config.json", json.dumps({"github_repo": "a/b", "note": mail}))
    found = PC.check(rel, [], None, strings=[secret])
    check(any("e-mail" in f and "config.json" in f for f in found), "privacy: the app zip's files are checked too")

    # make_release refuses to print the publish commands
    leaky = root / "leaky_base"
    shutil.copytree(tmp / "dist" / "base", leaky)
    m = json.loads((leaky / "mods_HD" / "manifest.json").read_text())
    m["note"] = "built in E" + colon + "\\private\\folder"
    (leaky / "mods_HD" / "manifest.json").write_text(json.dumps(m))
    try:
        MR.main(["--repo", "someone/otr", "--tag", "v1", "--app_version", "0.1.0", "--base", str(leaky),
                 "--out", str(root / "out"), "--skip_source_check"])
        check(False, "privacy: make_release refuses a release with private data")
    except SystemExit as e:
        check(e.code == 1, "privacy: make_release refuses a release with private data (no publish commands)")


def test_git_setup(tmp: Path):
    import subprocess

    import git_setup as G

    if not shutil.which("git"):
        print("(git not installed: git setup check skipped)")
        return
    repo = tmp / "gitrepo"
    (repo / "builder").mkdir(parents=True)
    shutil.copyfile(ROOT / ".gitignore", repo / ".gitignore")
    shutil.copyfile(ROOT / ".gitattributes", repo / ".gitattributes")
    (repo / "Install.bat").write_bytes(b"@echo off\r\necho hi\r\n")
    (repo / "builder" / "local_paths.json").write_text('{"private_strings": ["SecretFolderName"]}')
    (repo / "README.md").write_text("x")
    (repo / "app").mkdir()
    (repo / "app" / "main.py").write_text("print('hi')\n")
    for f in ("git_hooks.py", "privacy_check.py"):
        shutil.copyfile(ROOT / "builder" / f, repo / "builder" / f)
    old_root, old_id = G.REPO_ROOT, G.noreply_identity
    G.REPO_ROOT = repo
    G.noreply_identity = lambda: ("FullTablet", "123+FullTablet" + chr(64) + "users.noreply.github.com")
    env_keep = {k: os.environ.get(k) for k in ("GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM")}
    os.environ["GIT_CONFIG_GLOBAL"] = str(tmp / "empty_gitconfig")      # ignore the machine's own identity
    os.environ["GIT_CONFIG_NOSYSTEM"] = "1"
    try:
        s = G.git_state(repo)
        check(not s["initialized"] and any("not a git repository" in p for p in G.problems(s)),
              "git setup: uninitialized folder reported")
        lines = "\n".join(G.instructions(tag="v9.9.9"))
        check(lines.index("git init -b main") < lines.index("git add -A"),
              "git setup: instructions put git init before git add -A")
        check(G.apply() == 0 and G.problems(G.git_state(repo)) == [], "git setup: --apply makes the repository ready")
        s = G.git_state(repo)
        check(s["email"].endswith(G.NOREPLY) and s["remote"].endswith("osu-taiko-recommender.git"),
              "git setup: no-reply identity and remote set")
        lines = G.instructions(tag="v9.9.9")
        check(not any("git init" in x for x in lines), "git setup: no setup commands once ready")
        r = subprocess.run(["git", "-C", str(repo), "-c", "core.autocrlf=true", "add", "-A"], check=True,
                           capture_output=True, text=True)
        check("CRLF" not in r.stderr and "LF will be replaced" not in r.stderr,
              "git setup: no line-ending warnings with Windows' autocrlf (.gitattributes)")
        check(not G.git_state(repo)["private_tracked"], "git setup: git add -A leaves local_paths.json out")
        (repo / "dist_old" / "work").mkdir(parents=True)
        (repo / "dist_old" / "work" / "notes.json").write_text("{}")
        r = subprocess.run(["git", "-C", str(repo), "check-ignore", "-q", "dist_old/work/notes.json"])
        import git_hooks as GH
        check(r.returncode == 0 and GH.path_problems("dist_old/work/notes.json") and not GH.path_problems("app/distance.py"),
              "git setup: renamed build folders (dist_old/) are ignored by git and refused by the hooks")
        subprocess.run(["git", "-C", str(repo), "add", "-f", "builder/local_paths.json"], check=True, capture_output=True)
        check(any("tracked" in p for p in G.problems(G.git_state(repo))), "git setup: tracked local_paths.json reported")
        subprocess.run(["git", "-C", str(repo), "config", "user.email", "me" + chr(64) + "example.com"], check=True)
        check(any("no-reply" in p for p in G.problems(G.git_state(repo))), "git setup: real e-mail reported")
        real_fix = G.ownership_fix
        G.ownership_fix = lambda root=None: 'git config --global --add safe.directory "X:/repo"'
        try:
            s = G.git_state(repo)
            check(any("dubious ownership" in p for p in G.problems(s))
                  and G.setup_commands(s)[0].startswith("git config --global --add safe.directory"),
                  "git setup: 'dubious ownership' reported with the safe.directory command first")
        finally:
            G.ownership_fix = real_fix
        check(G.ownership_fix(repo) is None, "git setup: own folder isn't reported as dubious")

        # safety hooks
        def gitc(*a, **kw):
            return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, **kw)

        gitc("config", "user.email", "123+FullTablet" + chr(64) + "users.noreply.github.com")
        check(G.git_state(repo)["hooks"], "git hooks: installed by --apply")
        r = gitc("commit", "-m", "with private file")
        check(r.returncode != 0 and "local_paths.json" in r.stderr and "REFUSED" in r.stderr,
              "git hooks: pre-commit refuses builder/local_paths.json")
        gitc("rm", "--cached", "-q", "builder/local_paths.json")
        (repo / "dist").mkdir()
        (repo / "dist" / "big.bin").write_bytes(b"x")
        gitc("add", "-f", "dist/big.bin")
        r = gitc("commit", "-m", "with dist")
        check(r.returncode != 0 and "dist/big.bin" in r.stderr, "git hooks: pre-commit refuses dist/ even if forced")
        gitc("rm", "--cached", "-q", "dist/big.bin")
        (repo / "notes.txt").write_text("my folder is SecretFolderName\n")
        gitc("add", "notes.txt")
        r = gitc("commit", "-m", "private text")
        check(r.returncode != 0 and "SecretFolderName" in r.stderr, "git hooks: pre-commit refuses private strings")
        gitc("rm", "--cached", "-q", "notes.txt")
        r = gitc("commit", "-m", "clean")
        check(r.returncode == 0, "git hooks: a clean commit goes through" + ("" if r.returncode == 0 else ": " + r.stderr))
        bare = tmp / "remote.git"
        subprocess.run(["git", "init", "-q", "--bare", str(bare)], check=True)
        gitc("remote", "set-url", "origin", str(bare))
        r = gitc("push", "-q", "origin", "main")
        check(r.returncode == 0, "git hooks: clean push goes through" + ("" if r.returncode == 0 else ": " + r.stderr))
        gitc("add", "-f", "builder/local_paths.json")
        gitc("commit", "-q", "--no-verify", "-m", "sneak in")
        gitc("rm", "--cached", "-q", "builder/local_paths.json")
        gitc("commit", "-q", "-m", "and remove again")
        r = gitc("push", "-q", "origin", "main")
        check(r.returncode != 0 and "local_paths.json" in r.stderr,
              "git hooks: pre-push refuses a private file committed and deleted in a later commit")
        shutil.move(str(repo / "builder" / "git_hooks.py"), str(tmp / "git_hooks_moved.py"))
        r = gitc("commit", "--allow-empty", "-m", "no source")
        check(r.returncode != 0 and "missing" in r.stderr, "git hooks: commits refused when the source is missing")
        check(any("missing" in p for p in G.problems(G.git_state(repo))), "git setup: missing source files reported")
    finally:
        G.REPO_ROOT, G.noreply_identity = old_root, old_id
        for k, v in env_keep.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_private_downloads(tmp: Path, rel: Path, versions: dict):
    """Token mode (private repository) against a local fake GitHub: API JSON, asset download
    with Accept: octet-stream, redirect to a storage host that must NOT receive the token."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from taiko_core import packages

    files = {p.name: p.read_bytes() for p in rel.iterdir()}
    names = sorted(files)
    seen = {"storage_auth": [], "api_auth": []}

    class Storage(BaseHTTPRequestHandler):
        def do_GET(self):
            seen["storage_auth"].append(self.headers.get("Authorization"))
            data = files[names[int(self.path.rsplit("/", 1)[1])]]
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    storage = HTTPServer(("127.0.0.1", 0), Storage)

    class Api(BaseHTTPRequestHandler):
        def do_GET(self):
            seen["api_auth"].append(self.headers.get("Authorization"))
            if self.headers.get("Authorization") != "Bearer secret":
                self.send_response(404)
                self.end_headers()
                return
            base = f"http://127.0.0.1:{self.server.server_port}"
            assets = [{"name": n, "url": f"{base}/assets/{i}"} for i, n in enumerate(names)]
            seen.setdefault("paths", []).append(self.path)
            listing = "/repos/someone/otr/releases?per_page=100&page=1"
            if self.path in ("/repos/someone/otr/releases/latest", "/repos/someone/otr/releases/tags/v1", listing):
                body = json.dumps({"tag_name": "v1", "assets": assets}).encode()
                if self.path == listing:               # drafts are only in the list (tags/<draft tag> is a 404)
                    draft = [{"tag_name": "v2", "draft": True, "assets": [dict(a, url=a["url"] + "?draft")
                                                                          for a in assets]}]
                    body = json.dumps(draft + [{"tag_name": "v1", "draft": False, "assets": assets}]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/assets/") and self.headers.get("Accept") == "application/octet-stream":
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{storage.server_port}/blob/"
                                             f"{self.path.rsplit('/', 1)[1].split('?')[0]}")
                self.end_headers()
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, *a):
            pass

    api = HTTPServer(("127.0.0.1", 0), Api)
    for srv in (storage, api):
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    old_base, old_dir = packages.API_BASE, os.environ.get("OTR_DATA_DIR")
    packages.API_BASE = f"http://127.0.0.1:{api.server_port}"
    os.environ["OTR_DATA_DIR"] = str(tmp / "appdata_private")
    os.environ["OTR_GITHUB_TOKEN"] = "secret"
    try:
        remote = packages.fetch_versions("someone/otr")
        rp = packages.remote_packages(remote)
        check(rp["core"]["sha256"] == versions["packages"]["core"]["sha256"], "private repo: versions.json through the API")
        prog = []
        ms = packages.download_packages([("core", rp["core"]), ("mods_HDDT", rp["mods_HDDT"])],
                                        progress=lambda f, t: prog.append((f, t)))
        fr = [f for f, _ in prog]
        check([m["package"] for m in ms] == ["core", "mods_HDDT"] and packages.read_manifest("core") is not None
              and packages.read_manifest("mods_HDDT") is not None and fr == sorted(fr) and fr[-1] > 0.99
              and any(t.startswith("2/2: HDDT charts") for _, t in prog),
              f"private repo: core ({len(rp['core']['parts'])} parts) and the HDDT pack downloaded one after the "
              "other with one progress bar, and installed")
        check(seen["storage_auth"] and all(a is None for a in seen["storage_auth"]) and
              all(a == "Bearer secret" for a in seen["api_auth"]),
              "private repo: token sent to the API only, dropped on the redirect to storage")
        # a draft release (OTR_TEST_RELEASE): found through the release list, its assets downloaded
        os.environ["OTR_TEST_RELEASE"] = "v2"
        seen["paths"].clear()
        remote2 = packages.fetch_versions("someone/otr")
        rp2 = packages.remote_packages(remote2)
        ent = json.loads(json.dumps(rp2["mods_HD"]).replace("/download/v1/", "/download/v2/"))
        packages.download_packages([("mods_HD", ent)])
        check(packages.test_release() == "v2" and rp2["core"]["sha256"] == versions["packages"]["core"]["sha256"]
              and "/repos/someone/otr/releases/tags/v2" in seen["paths"]
              and "/repos/someone/otr/releases?per_page=100&page=1" in seen["paths"]
              and "/repos/someone/otr/releases/latest" not in seen["paths"]
              and any(p.endswith("?draft") for p in seen["paths"]) and packages.read_manifest("mods_HD") is not None,
              "draft release: OTR_TEST_RELEASE=v2 finds the draft through the release list (not 'latest'), and "
              "downloads its versions.json and packages")
        try:
            packages._release_cache.clear()
            os.environ["OTR_TEST_RELEASE"] = "v9"
            packages.fetch_versions("someone/otr")
            missing_msg = ""
        except packages.PackageError as e:
            missing_msg = str(e)
        del os.environ["OTR_GITHUB_TOKEN"]
        check("no release v9" in missing_msg and packages.test_release() == "" and packages.test_release_ignored(),
              "draft release: an unknown tag says so; without the token OTR_TEST_RELEASE is ignored (and reported)")
    finally:
        packages.API_BASE = old_base
        os.environ.pop("OTR_GITHUB_TOKEN", None)
        os.environ.pop("OTR_TEST_RELEASE", None)
        if old_dir:
            os.environ["OTR_DATA_DIR"] = old_dir
        api.shutdown()
        storage.shutdown()


def test_gui(tmp: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PySide6.QtCore import QCoreApplication, Qt
        from PySide6.QtWidgets import QApplication
    except ImportError:
        print("(PySide6 not installed: GUI check skipped)")
        return
    import time as _time

    from taiko_gui import worker
    from taiko_gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.show()

    def wait_tasks(timeout=60):
        t0 = _time.time()
        while worker._running and _time.time() - t0 < timeout:
            QCoreApplication.processEvents()
            _time.sleep(0.01)
        QCoreApplication.processEvents()

    rt = win.recommend
    rt.get_recommendations()
    wait_tasks()
    n = rt.table.rowCount()
    check(n > 0, f"GUI: recommendations table filled ({n} rows)")
    rt.mod_boxes[64].setChecked(True)
    rt.mod_boxes[256].setChecked(True)                       # DT and HT are incompatible
    check(not rt.mod_boxes[64].isChecked() and rt.selected_mods() == 256, "GUI: checking HT unchecks DT")
    rt.mod_boxes[256].setChecked(False)
    check(rt.target.minimum() > 0 and rt.target.maximum() < 100, "GUI: target accuracy strictly inside (0%, 100%)")
    before = win.state.user.count_plays()
    heads = [rt.table.horizontalHeaderItem(c).text() for c in range(rt.table.columnCount())]
    check(heads[:12] == ["URL", "osu!direct", "chart", "mapper", "length", "mods", "★", "neo ★", "expected accuracy",
                         "expected misses", "FC probability", "SS probability"]
          and heads[12:17] == ["α", "β", "γ", "δ", "ε"] and heads[17:] == ["details", "your accuracy (%)", "your misses"],
          "GUI: columns URL, osu!direct, chart, mapper, length, mods, ★, neo ★, expected accuracy, expected misses, "
          "FC and SS probability, α–ε, details, your accuracy, your misses")
    from taiko_gui.tabs import (NEO_STAR_TIP, NO_STAR_IMPORTED_TIP, NO_STAR_TIP, STAR_TIP, format_star,
                                star_items)
    from taiko_core.app_state import ChartRef as _CR
    cells_ok = all(rt.table.item(i, rt.COL_STAR).text() == format_star(win.state.osu_star(r["ref"], r["mods"]))
                   and rt.table.item(i, rt.COL_NEO_STAR).text() == format_star(r["neo_star"])
                   and r["neo_star"] is not None for i, r in enumerate(rt.recs))
    from taiko_core.recommend import ChartModel as _CM
    cm0 = _CM(win.state.variant(rt.recs[0]["ref"], rt.recs[0]["mods"]), win.state.quantiles)
    neo_ok = abs(win.state.chart_neo_star(cm0) - rt.recs[0]["neo_star"]) < 1e-12
    _, neo_blank = star_items({"star": None, "neo_star": None}, False)
    st_imp, _ = star_items({"star": None, "neo_star": 3.0}, True)
    st_rank, _ = star_items({"star": None, "neo_star": 3.0}, False)
    st_has, _ = star_items({"star": 4.567, "neo_star": 3.0}, False)
    b4 = win.state.base.find(beatmap_id=4)[0]
    check(cells_ok and neo_ok and rt.table.horizontalHeaderItem(rt.COL_STAR).toolTip() == STAR_TIP
          and rt.table.horizontalHeaderItem(rt.COL_NEO_STAR).toolTip() == NEO_STAR_TIP
          and st_imp.text() == "" and st_imp.toolTip() == NO_STAR_IMPORTED_TIP and "local database" in NO_STAR_IMPORTED_TIP
          and st_rank.toolTip() == NO_STAR_TIP and st_has.text() == "4.57" and neo_blank.text() == ""
          and win.state.osu_star(_CR("base", b4), 64 | 8) == 4.9 and win.state.osu_star(_CR("base", b4), 0) == 3.5
          and win.state.osu_star(_CR("comp", b4), 0) is None,
          "GUI: recommendations show ★ (osu!'s rating, HD/FL ignored) and neo ★ (2 decimals) between mods and expected "
          "accuracy; a blank ★ explains why (imported chart / not in the local database)")
    from taiko_gui.tabs import format_prob
    fc_txt, ss_txt = rt.table.item(0, rt.COL_FC).text(), rt.table.item(0, rt.COL_SS).text()
    check(fc_txt == format_prob(rt.recs[0]["fc"]) and ss_txt == format_prob(rt.recs[0]["ss"])
          and [format_prob(x) for x in (0.5, 0.0123456, 0.00005, 0.0000499, 1e-30, 0.0)]
          == ["50.00%", "1.23%", "0.01%", "<0.01%", "<0.01%", "<0.01%"]
          and "full combo" in rt.table.item(0, rt.COL_FC).toolTip(),
          f"GUI: FC / SS probabilities with 2 decimals, '<0.01%' below ({fc_txt}, {ss_txt})")
    # search ranges
    ed = rt.range_edits
    check([ed[k].text() for k in ("acc_min", "acc_max", "fc_min", "fc_max", "ss_min", "ss_max")]
          == ["96.00", "98.00", "", "", "", ""] and ed["fc_min"].placeholderText() == "any",
          "GUI: search ranges default to expected accuracy 96-98%, FC/SS empty ('any')")
    ed["fc_min"].setText("12,5%")
    rt._range_edited(ed["fc_min"])
    saved_fc = win.state.recommendation_settings()["fc_min"]
    ed["fc_max"].setText("abc")
    rt._range_edited(ed["fc_max"])
    bad_marked = "rgb(255, 200, 200)" in ed["fc_max"].styleSheet() and "isn't a percentage" in (rt.settings_problem() or "")
    ed["fc_max"].setText("")
    rt._range_edited(ed["fc_max"])
    check(abs(saved_fc - 0.125) < 1e-12 and ed["fc_min"].text() == "12.50" and bad_marked
          and ed["fc_max"].styleSheet() == "" and rt.settings_problem() is None,
          "GUI: a range box accepts '12,5%' (saved as 12.50%), marks text it can't read, empty = no limit")
    orig_target = rt.target.value()
    saved_target = win.state.recommendation_settings()["target"]
    rt.target.setValue(99.0)                                          # outside 96-98%
    t_problem, t_marked = rt.ranges_note.text(), "rgb(255, 200, 200)" in rt.target.styleSheet()
    t_saved = win.state.recommendation_settings()["target"]
    rt.target.setValue(orig_target)
    check("must be inside the expected accuracy range" in t_problem and t_marked and abs(t_saved - saved_target) < 1e-12
          and rt.target.styleSheet() == "" and rt.settings_problem() is None and 96 <= orig_target <= 98,
          "GUI: a target outside the expected-accuracy range turns red with the reason under the ranges, and isn't "
          "saved until it fits again")
    for k in ("acc_min", "acc_max", "fc_min"):
        ed[k].setText("")
        rt._range_edited(ed[k])
    warned_r = []
    from taiko_gui import tabs as _TR
    real_warn_r = _TR.QMessageBox.warning
    _TR.QMessageBox.warning = staticmethod(lambda *a, **k: warned_r.append(a[1:3]))
    try:
        n_before_search = len(rt.recs)
        rt.get_recommendations(confirm=False)
        wait_tasks()
    finally:
        _TR.QMessageBox.warning = real_warn_r
    check(warned_r and "at least one search range" in warned_r[0][1] and len(rt.recs) == n_before_search
          and "at least one search range" in rt.ranges_note.text(),
          "GUI: no search range set -> a warning, no search, and the note under the ranges says why")
    ed["fc_min"].setText(f"{min(r['fc'] for r in rt.recs) * 100 + 0.001:.3f}")
    rt._range_edited(ed["fc_min"])
    rt.get_recommendations(confirm=False)
    wait_tasks()
    greys = [rt.table.item(i, rt.COL_FC).foreground().color() == Qt.gray for i in range(len(rt.recs))]
    inside = [r["in_range"]["fc"] for r in rt.recs]
    check(greys == [not x for x in inside] and any(inside) and not any(
        rt.table.item(i, rt.COL_EXPECTED).foreground().color() == Qt.gray for i in range(len(rt.recs))),
          "GUI: with an FC minimum, FC values below it are grey (expected accuracy isn't, its range is unused)")
    for k, v in (("acc_min", "96"), ("acc_max", "98"), ("fc_min", "")):
        ed[k].setText(v)
        rt._range_edited(ed[k])
    rt.get_recommendations(confirm=False)
    wait_tasks()
    from PySide6.QtWidgets import QLabel as _QLabel, QPushButton as _QPushButton
    labels = {w.text() for w in rt.findChildren(_QLabel)}
    check("prioritize this skill" in labels and "charts to search" in labels and "charts to show" in labels
          and not any("(K)" in t or "(S)" in t for t in labels), "GUI: settings labels without K/S")
    r0 = rt.recs[0]
    bid = r0["info"]["beatmap_id"]
    url_btn = rt.table.cellWidget(0, rt.COL_URL)
    direct_btn = rt.table.cellWidget(0, rt.COL_DIRECT)
    check(isinstance(url_btn, _QPushButton) and url_btn.text() == f"https://osu.ppy.sh/b/{bid}"
          and isinstance(direct_btn, _QPushButton) and direct_btn.text() == f"osu://b/{bid}",
          "GUI: URL and osu!direct buttons with the chart's beatmap ID")
    from taiko_gui.tabs import beatmap_urls
    check(beatmap_urls({"beatmap_id": None}) is None and beatmap_urls({"beatmap_id": 0}) is None
          and beatmap_urls({"beatmap_id": -1}) is None, "GUI: no links without a beatmap ID")
    opened = []
    from taiko_gui import widgets as _W
    real_open = _W.QDesktopServices.openUrl
    _W.QDesktopServices.openUrl = staticmethod(lambda u: opened.append(u.toString()))
    try:
        url_btn.click()
        direct_btn.click()
    finally:
        _W.QDesktopServices.openUrl = real_open
    check(opened == [f"https://osu.ppy.sh/b/{bid}", f"osu://b/{bid}"], "GUI: link buttons open their URLs")
    from taiko_core.app_state import ChartRef as _ChartRef
    n_rows = rt.table.rowCount()
    rt.table.setRowCount(n_rows + 1)
    rt.fill_row(n_rows, dict(r0, ref=_ChartRef("comp", 1)))           # same chart, as if imported
    iu, idr = rt.table.cellWidget(n_rows, rt.COL_URL), rt.table.cellWidget(n_rows, rt.COL_DIRECT)
    opened.clear()
    _W.QDesktopServices.openUrl = staticmethod(lambda u: opened.append(u.toString()))
    try:
        iu.click()
        idr.click()
    finally:
        _W.QDesktopServices.openUrl = real_open
    check("color: gray" in iu.styleSheet() and "color: gray" in idr.styleSheet() and iu.isEnabled()
          and "imported charts" in iu.toolTip() and "imported charts" in idr.toolTip()
          and "color: gray" not in url_btn.styleSheet() and "imported" not in url_btn.toolTip()
          and opened == [f"https://osu.ppy.sh/b/{bid}", f"osu://b/{bid}"],
          "GUI: imported charts' links are grey but work, and their tooltip warns about the beatmap ID")
    rt.table.setRowCount(n_rows)
    chart_btn = rt.table.cellWidget(0, rt.COL_CHART)
    chart_btn.click()
    from PySide6.QtGui import QGuiApplication as _QGA
    want = f'{r0["info"]["artist"]} {r0["info"]["title"]} {r0["info"]["version"]}'
    check(isinstance(chart_btn, _QPushButton) and _QGA.clipboard().text() == want,
          "GUI: clicking the chart name copies 'Artist Title Difficulty' to the clipboard")
    from taiko_gui.tabs import search_text
    check(search_text({"artist": "A", "title": None, "version": "Oni"}) == "A Oni", "GUI: copy text skips missing fields")
    check(search_text({"artist": "Kobaryo", "title": "Yura-Yura Sweet Genocide [feat. t+pazolite]", "version": "Muzukashii"})
          == "Kobaryo Yura-Yura Sweet Genocide feat. t+pazolite Muzukashii"
          and search_text({"artist": "A", "title": "B", "version": "[Inner Oni]"}) == "A B Inner Oni",
          "GUI: copy text drops square brackets (osu!'s search treats [..] as a difficulty filter)")
    check(rt.table.item(0, rt.COL_MAPPER).text() == (r0["info"].get("creator") or ""), "GUI: mapper column")
    from taiko_core.mods import format_length as _fl, played_length as _pl
    check(rt.table.item(0, rt.COL_LENGTH).text() == _fl(_pl(r0["info"]["length_s"], r0["mods"]))
          and len(rt.table.item(0, rt.COL_LENGTH).text()) == 5, "GUI: length column (mm:ss at the mods' speed)")
    check(heads[-3] == "details" and rt.COL_DETAILS == len(heads) - 3
          and rt.table.cellWidget(0, rt.COL_DETAILS).text() == "click here!",
          "GUI: 'details' column (left of the inputs) with 'click here!' buttons")
    em_text = rt.table.item(0, rt.COL_EXP_MISSES).text()
    check(em_text == f"{r0['expected_misses']:.1f}" and "expected number of misses" in rt.table.item(0, rt.COL_EXP_MISSES).toolTip(),
          f"GUI: expected misses shown with 1 decimal ({em_text})")
    from PySide6.QtCore import QEvent as _QEvent
    from taiko_gui.details import ChartDetailsDialog
    inf = r0["info"]
    base_head = f"{inf['artist']} - {inf['title']} [{inf['version']}] mapped by {inf['creator']}"
    opened_ok = []
    for attempt in range(3):                       # open, close, open again (closing deletes the window)
        rt.table.cellWidget(0, rt.COL_DETAILS).click()
        wait_tasks()
        dd = rt._detail_windows[-1] if rt._detail_windows else None
        opened_ok.append(isinstance(dd, ChartDetailsDialog) and dd.isVisible())
        if attempt < 2:
            dd.close()
            QCoreApplication.sendPostedEvents(None, _QEvent.DeferredDelete)
            QCoreApplication.processEvents()
    check(all(opened_ok) and len(rt._detail_windows) == 1,
          "GUI: the details window opens again after being closed (closed ones are forgotten)")
    n_mods = len(win.state.db(r0["ref"].source).mods_of(r0["ref"].chart_id))
    heads_ok = dd.head.text() == base_head and r0["mods"] == 0           # NM: no '+ NM'
    rows_ok = dd.table.rowCount() == n_mods and dd.table.columnCount() == 14 \
        and [dd.table.horizontalHeaderItem(c).text() for c in range(4)] == ["mods", "★", "neo ★", "expected accuracy"] \
        and dd.table.horizontalHeaderItem(4).text() == "expected misses" \
        and dd.table.item(0, 4).text() == f"{dd.details['rows'][0]['expected_misses']:.1f}" \
        and dd.table.horizontalHeaderItem(5).text() == "FC probability" \
        and dd.table.item(0, 5).text() == format_prob(dd.details["rows"][0]["fc"]) \
        and dd.table.horizontalHeaderItem(6).text() == "SS probability" \
        and dd.table.item(0, 6).text() == format_prob(dd.details["rows"][0]["ss"]) \
        and dd.table.horizontalHeaderItem(12).text() == "plot" and dd.table.cellWidget(0, 12).text() == "click here" \
        and dd.table.horizontalHeaderItem(13).text() == "add to list" and dd.table.cellWidget(0, 13).text() == "add"
    curve_ok = dd.curve.n == inf["n_notes"] and abs(dd.curve.mean - r0["expected"]) < 1e-9
    miss_ok = (dd.miss_curve.n == inf["n_notes"] and dd.miss_curve.kind == "miss"
               and abs(dd.miss_curve.mean * inf["n_notes"] - r0["expected_misses"]) < 1e-6
               and f"{r0['expected_misses']:.1f} expected misses" in dd.sub_miss.text())

    def bold_rows():
        return [dd.table.item(i, 0).text() for i in range(dd.table.rowCount()) if dd.table.item(i, 0).font().bold()]

    first_bold = bold_rows()
    shot(dd, "details_window")
    check(heads_ok and rows_ok and curve_ok and first_bold == ["NM"],
          "GUI: details window: header without '+ NM', per-note curve (mean = expected accuracy), every mod combination "
          "with its expected misses")
    from taiko_core.curve import colors as _colors, curve_stats as _cs
    st_m = _cs(dd.details["per_note_miss"])
    zmax = int(np.argmax(st_m["z"]))
    check(miss_ok and dd.miss_curve.cols[zmax].getRgb()[:3] == _colors([-st_m["z"][zmax]])[0],
          "GUI: details window: second graph = miss chance per note (mean x notes = expected misses; red = more misses)")
    dt_row = next(i for i in range(dd.table.rowCount()) if dd.table.item(i, 0).text() == "HDDT")
    old_mean = dd.curve.mean
    dd.table.cellWidget(dt_row, 12).click()
    want_mean = float(np.mean(dd.details["rows"][dt_row]["per_note"]))
    want_miss = float(np.mean(dd.details["rows"][dt_row]["per_note_miss"]))
    check(dd.head.text() == base_head + " + HDDT" and bold_rows() == ["HDDT"] and abs(dd.curve.mean - want_mean) < 1e-12
          and abs(dd.curve.mean - old_mean) > 0 and abs(want_mean - float(dd.table.item(dt_row, 3).text()[:-1]) / 100) < 6e-5
          and abs(dd.miss_curve.mean - want_miss) < 1e-12,
          "GUI: 'plot' buttons switch the header and both curves to that mod combination")
    from PySide6.QtCore import QPointF as _QPointF
    from PySide6.QtGui import QMouseEvent as _QMouseEvent
    from PySide6.QtWidgets import QToolTip as _QToolTip
    rect = dd.curve.plot_rect()
    k = 3
    pos = _QPointF(rect.left() + k / (dd.curve.n - 1) * rect.width(), rect.center().y())
    ev = _QMouseEvent(_QEvent.MouseMove, pos, dd.curve.mapToGlobal(pos), Qt.NoButton, Qt.NoButton, Qt.NoModifier)
    shown = []
    real_show = _QToolTip.showText
    _QToolTip.showText = staticmethod(lambda _p, text, *a, **kw: shown.append(text))
    try:
        dd.curve.mouseMoveEvent(ev)
    finally:
        _QToolTip.showText = real_show
    raw_k = dd.details["rows"][dt_row]["per_note"][k]
    check(shown == [f"note {k + 1}: {raw_k * 100:.2f}% expected"] and abs(raw_k - dd.curve.y[k]) > 0,
          "GUI: hovering the graph shows the real (unsmoothed) expected accuracy of the note")
    n_recs = len(rt.recs)
    from taiko_gui.tabs import NEO_STAR_TIP as _NEO_TIP, STAR_TIP as _STAR_TIP, format_star as _fstar
    drows = dd.details["rows"]
    by_label = {r["mods_label"]: i for i, r in enumerate(drows)}
    stars_ok = all(dd.table.item(i, 1).text() == _fstar(win.state.osu_star(r0["ref"], r["mods"]))
                   and dd.table.item(i, 2).text() == _fstar(r["neo_star"]) and r["neo_star"] is not None
                   for i, r in enumerate(drows))
    check(stars_ok and dd.table.item(by_label["HDDT"], 1).text() == dd.table.item(by_label["DT"], 1).text()
          and dd.table.horizontalHeaderItem(1).toolTip() == _STAR_TIP
          and dd.table.horizontalHeaderItem(2).toolTip() == _NEO_TIP and "balanced skill set" in _NEO_TIP
          and "hit 98% of the notes" in _NEO_TIP and "accuracy" not in _NEO_TIP,
          "GUI: details window: ★ (osu!, HD/FL ignored: HDDT = DT) and neo ★ for every mod combination, with "
          "explanations on the headers")
    dd.table.cellWidget(dt_row, 13).click()                    # add HDDT to the list
    QCoreApplication.processEvents()
    added = rt.recs[-1] if len(rt.recs) == n_recs + 1 else None
    import shiboken6
    closed = not shiboken6.isValid(dd) or not dd.isVisible()
    check(added is not None and added["mods"] == 72 and added["ref"] == r0["ref"] and closed
          and rt.table.rowCount() == n_recs + 1 and rt.table.item(n_recs, rt.COL_MODS).text() == "HDDT",
          "GUI: details 'add' buttons append the chart with that mod combination to the list and close the window")
    check(isinstance(rt.table.itemDelegateForColumn(rt.COL_ACC), _W.EditableCellDelegate)
          and rt.table.item(0, rt.COL_ACC).text() == "", "GUI: accuracy cells drawn as inputs, text starts empty")
    fmt = _W.format_accuracy_shorthand
    check([fmt(x) for x in ("97", "974", "7685", "100", "1000", "9", "12345", "97.5", "", "9x")]
          == ["97.00", "97.40", "76.85", "100.00", "100.00", "9", "12345", "97.5", "", "9x"],
          "GUI: accuracy shorthand 97 -> 97.00, 974 -> 97.40, 7685 -> 76.85 (only 2-4 digits)")
    from PySide6.QtWidgets import QLineEdit as _QLineEdit
    deleg = rt.table.itemDelegateForColumn(rt.COL_ACC)
    ed = _QLineEdit()
    ed.setText("7685")
    deleg.setModelData(ed, rt.table.model(), rt.table.model().index(1, rt.COL_ACC))
    check(rt.table.item(1, rt.COL_ACC).text() == "76.85", "GUI: typed '7685' is stored as '76.85'")
    rt.table.item(1, rt.COL_ACC).setText("")
    from PySide6.QtTest import QTest
    rt.table.editItem(rt.table.item(1, rt.COL_ACC))
    QCoreApplication.processEvents()
    live = deleg.open_editor
    live.setText("974")
    QTest.mouseClick(rt.result_info, Qt.LeftButton)            # a label: takes no keyboard focus
    QCoreApplication.processEvents()
    check(live is not None and rt.table.item(1, rt.COL_ACC).text() == "97.40" and deleg.open_editor is None,
          "GUI: clicking anywhere outside the accuracy box converts '974' to '97.40' at once")
    rt.table.item(1, rt.COL_ACC).setText("")
    # ---- adding a chart by hand at the bottom of the list
    from taiko_gui import tabs as _TT
    btn_order = [rt.get_btn, rt.add_btn]
    lay_ok = all(b.isEnabled() for b in btn_order) and rt.add_btn.x() > rt.get_btn.x()
    base_db = win.state.base
    all_ids = [r["chart_id"] for r in base_db.search("", 100)]
    no_hd = set(all_ids[:3])                                     # pretend these lack HD
    real_mods_of = type(base_db).mods_of
    type(base_db).mods_of = lambda self, cid: [m for m in real_mods_of(self, cid) if not (cid in no_hd and m == 8)]
    try:
        sd = _W.ChartSearchDialog(win.state, 8, win)
        sd.query.setText("")
        sd.search()
        flags = [(sd.results.item(i).data(Qt.UserRole) is None, sd.results.item(i)) for i in range(sd.results.count())]
        reds = [f for f, _ in flags]
        red_items = [it for f, it in flags if f]
        order_ok = reds == sorted(reds) and sum(reds) == len(no_hd)
        red_ok = all(not (it.flags() & Qt.ItemIsSelectable) and it.foreground().color().red() > 150
                     and "no HD version" in it.toolTip() for it in red_items)
        sd.results.setCurrentItem(red_items[0])
        cant_pick = sd.selected_ref() is None and not sd.ok_button.isEnabled()
        sd.results.setCurrentRow(0)
        can_pick = sd.selected_ref() is not None and sd.ok_button.isEnabled()
        sd.close()
    finally:
        type(base_db).mods_of = real_mods_of
    check(lay_ok and order_ok and red_ok and cant_pick and can_pick,
          "GUI: 'add a chart' search: charts lacking the selected mods are red, unselectable, with a tooltip, listed last")
    n_before = rt.table.rowCount()
    pick_bid = r0["info"]["beatmap_id"]

    def fake_exec(self):
        self.query.setText(str(pick_bid))
        self.search()
        self.results.setCurrentRow(0)
        return 1

    real_exec = _TT.ChartSearchDialog.exec
    _TT.ChartSearchDialog.exec = fake_exec
    try:
        rt.add_chart()
    finally:
        _TT.ChartSearchDialog.exec = real_exec
    last = rt.recs[-1]
    check(rt.table.rowCount() == n_before + 1 and len(rt.recs) == n_before + 1
          and last["info"]["beatmap_id"] == pick_bid and last["mods"] == rt.selected_mods()
          and rt.table.cellWidget(n_before, rt.COL_DETAILS) is not None
          and abs(last["expected"] - win.state.expected_accuracy(last["ref"], last["mods"])) < 1e-12,
          "GUI: 'add a chart' appends the picked chart (with the selected mods) at the bottom of the list")
    def type_play(i, target, misses, acc_text=None):
        ref = rt.recs[i]["ref"]
        txt = acc_text if acc_text is not None else f"{possible_accuracy(win.state, ref, target, misses) * 100:.2f}"
        rt.table.item(i, rt.COL_ACC).setText(txt)
        rt.table.item(i, rt.COL_MISSES).setText(str(misses))
        return txt

    type_play(0, 0.985, 0)
    type_play(min(2, n - 1), 0.91, 1, None)
    rt.table.item(min(2, n - 1), rt.COL_ACC).setText(rt.table.item(min(2, n - 1), rt.COL_ACC).text() + "%")
    check(not rt.table.item(0, rt.COL_ACC).data(_W.INVALID_ROLE) and isinstance(
        rt.table.itemDelegateForColumn(rt.COL_MISSES), _W.EditableCellDelegate),
        "GUI: a possible accuracy and miss count are not marked; the misses box is an input too")
    n_nt = win.state.note_count(rt.recs[1]["ref"])
    rt.table.item(1, rt.COL_ACC).setText("100.00")
    rt.table.item(1, rt.COL_MISSES).setText("1")
    red = bool(rt.table.item(1, rt.COL_ACC).data(_W.INVALID_ROLE)) and bool(rt.table.item(1, rt.COL_MISSES).data(_W.INVALID_ROLE))
    tip = rt.table.item(1, rt.COL_MISSES).toolTip()
    shot(win, "recommendations_invalid_row")
    check(red and "every other note great" in tip and f"({n_nt:,} notes)" in tip,
          f"GUI: an impossible accuracy / miss count turns both boxes red, the tooltip says why ({tip})")
    rt.table.item(1, rt.COL_MISSES).setText("0")
    check(not rt.table.item(1, rt.COL_ACC).data(_W.INVALID_ROLE), "GUI: fixing the misses clears the red mark")
    rt.table.item(1, rt.COL_ACC).setText("")
    rt.table.item(1, rt.COL_MISSES).setText("")
    rt.submit()
    wait_tasks()
    after = win.state.user.count_plays()
    check(after == before + (2 if n > 2 else 1), "GUI: submitting stores the filled rows as plays")
    check(rt.table.rowCount() > 0 and win.state.current_skill()["method"] == "plays",
          "GUI: skill re-estimated and new recommendations shown")
    from taiko_gui.widgets import format_change, format_star_change, skill_text
    cur_sk = win.state.current_skill()
    prev_sk = win.state.user.previous_skill()
    want_change = cur_sk["quantiles"] - win.state.quantiles.quantiles_of(prev_sk["skill"])
    sp = rt.skill
    star0 = float(win.state.neo_star(cur_sk["quantiles"][0]))
    dstar0 = star0 - float(win.state.neo_star(cur_sk["quantiles"][0] - want_change[0]))
    lab_star = sp.labels[0].text()
    check(win.state.skill_display == "stars" and sp.display.currentData() == "stars" and sp.display.isEnabled()
          and lab_star.startswith(f"{star0:.2f}★") and format_star_change(dstar0) in lab_star
          and sp.heading.text().startswith("your skill (neo ★") and "miss about 2%" in sp.heading.text()
          and "98% of the notes" in sp.labels[0].toolTip(),
          "GUI: skill panel shows neo ★ by default (each dimension on the star scale, with its change)")
    sp.display.setCurrentIndex(sp.display.findData("percentiles"))
    lab0 = sp.labels[0].text()
    check(cur_sk["change"] is not None and np.allclose(cur_sk["change"], want_change)
          and lab0.startswith(f"{cur_sk['quantiles'][0] * 100:.2f}%") and format_change(want_change[0]) in lab0
          and "color:gray" in lab0 and "change since the previous estimate" in sp.note.text()
          and win.state.user.get("skill_display") == "percentiles"
          and sp.heading.text() == "your skill (percentile among all plays by the top 10,000 players)",
          "GUI: skill panel toggled to percentiles (remembered): each percentile with its change")
    saved_scale = win.state.star_scale
    win.state.user.set("skill_display", "stars")
    win.state.star_scale = None                                       # e.g. a damaged installation
    sp.refresh()
    fallback_ok = (sp.labels[0].text().startswith(f"{cur_sk['quantiles'][0] * 100:.2f}%")
                   and not sp.display.isEnabled() and win.state.skill_display == "percentiles"
                   and win.state.chart_neo_star(None) is None)
    win.state.star_scale = saved_scale
    sp.refresh()
    check(fallback_ok and sp.labels[0].text().startswith(f"{star0:.2f}★"),
          "GUI: without a star scale the panel shows percentiles (toggle disabled); with it, neo ★ again")
    check([format_change(x) for x in (0.032, -0.0105, 0.0, 0.00004)] == ["+3.20%", "−1.05%", "±0.00%", "±0.00%"]
          and skill_text(0.4665, None, 12) == "46.65%", "GUI: change format +3.20% / −1.05% / ±0.00%; none without a previous estimate")
    # ---- unsubmitted plays when asking for new recommendations
    asked_n = []

    def run_with(choice):
        rt.ask_unsubmitted = lambda n: asked_n.append(n) or choice
        type_play(0, 0.95, 0)
        before_plays, before_recs = win.state.user.count_plays(), list(rt.recs)
        rt.get_recommendations()
        wait_tasks()
        return before_plays, before_recs

    bp, br = run_with("cancel")
    cancel_ok = (win.state.user.count_plays() == bp and rt.recs == br and rt.table.item(0, rt.COL_ACC).text() != ""
                 and asked_n == [1])
    bp, br = run_with("discard")
    discard_ok = win.state.user.count_plays() == bp and rt.recs is not br and rt.typed_rows() == 0
    bp, br = run_with("submit")
    submit_ok = win.state.user.count_plays() == bp + 1 and rt.typed_rows() == 0 and len(rt.recs) > 0
    # submit chosen, but one accuracy is invalid: warning, nothing recorded, no search
    from taiko_gui import tabs as _TT2
    warned = []
    real_warning = _TT2.QMessageBox.warning
    _TT2.QMessageBox.warning = staticmethod(lambda *a, **k: warned.append(a[1:3]))
    try:
        rt.ask_unsubmitted = lambda n: "submit"
        good0 = type_play(0, 0.97, 0)
        rt.table.item(1, rt.COL_ACC).setText("abc")
        rt.table.item(1, rt.COL_MISSES).setText("0")
        rt.table.item(2, rt.COL_ACC).setText("101")
        rt.table.item(2, rt.COL_MISSES).setText("0")
        rt.table.item(3, rt.COL_ACC).setText("99.00")                          # misses missing
        type_play(4, 0.9, 0, acc_text="100.00")
        rt.table.item(4, rt.COL_MISSES).setText("2")                           # impossible with 2 misses
        bp, br = win.state.user.count_plays(), list(rt.recs)
        rt.get_recommendations()
        wait_tasks()
    finally:
        _TT2.QMessageBox.warning = real_warning
    sel_rows = sorted({ix.row() for ix in rt.table.selectedIndexes()})
    msg = warned[0][1] if warned else ""
    invalid_ok = (win.state.user.count_plays() == bp and rt.recs == br and len(warned) == 1
                  and warned[0][0] == "invalid plays" and "row 2" in msg and "row 3" in msg
                  and "type the number of misses too" in msg and "every other note great" in msg
                  and "row 1:" not in msg and "no new recommendations were searched" in msg
                  and sel_rows == [1, 2, 3, 4] and rt.table.item(0, rt.COL_ACC).text() == good0)
    check(invalid_ok, "GUI: submitting with invalid entries (bad accuracy, missing misses, impossible combination) "
                      "warns listing why, records nothing and doesn't search")
    for i in range(5):
        rt.table.item(i, rt.COL_ACC).setText("")
        rt.table.item(i, rt.COL_MISSES).setText("")
    asked_n.clear()
    rt.get_recommendations()                        # nothing typed: no question
    wait_tasks()
    del rt.ask_unsubmitted
    check(cancel_ok and discard_ok and submit_ok and asked_n == [],
          "GUI: typed but unsubmitted accuracies: cancel keeps them, discard drops them, submit records them; "
          "both then get new recommendations")
    dlg = _W.ChartPickerDialog(win.state, win)
    dlg.query.setText(str(bid))
    dlg.search()
    first = dlg.results.item(0).text()
    binfo = win.state.chart_info(dlg.results.item(0).data(Qt.UserRole))
    check(first == f"{binfo['artist']} - {binfo['title']} [{binfo['version']}] (ranked #{bid}) mapped by {binfo['creator']}",
          "GUI: add-play list shows 'Artist - Title [Diff] (ranked #id) mapped by Mapper'")
    dlg.results.setCurrentRow(0)
    dlg.mod_row.set_value(0)
    dlg.update_ok()
    ok_nm = dlg.ok_button.isEnabled() and dlg.selection()[1] == 0
    dlg.mod_row.boxes[1024].setChecked(True)                        # FL: never in the database
    ok_fl = dlg.ok_button.isEnabled()
    dlg.mod_row.boxes[1024].setChecked(False)
    dlg.mod_row.boxes[64].setChecked(True)
    dlg.mod_row.boxes[256].setChecked(True)                         # HT unchecks DT
    check(ok_nm and not ok_fl and dlg.mod_row.value() == 256 and dlg.ok_button.isEnabled(),
          "GUI: add-play dialog uses mod checkboxes, OK only for combinations the chart has")
    dlg.mod_row.set_value(0)
    dlg.update_ok()
    cta = _W.check_typed_accuracy
    check([cta(x) for x in ("97", "974", "7685", "100", "1000", "96854", "101.5", "97.25", "97,5 %", "5")]
          == [(97.0, "97.00"), (97.4, "97.40"), (76.85, "76.85"), (100.0, "100.00"), (100.0, "100.00"),
              (100.0, "100.00"), (100.0, "100.00"), (97.25, None), (97.5, None), (5.0, None)],
          "GUI: add-play accuracy: shorthand and >100% need confirmation, plain values don't")
    asked = []

    dref = dlg.current_ref()
    p95 = possible_accuracy(win.state, dref, 0.95, 0)
    short = f"{p95 * 100:.2f}".replace(".", "")                      # e.g. '9655': 4-digit shorthand
    plain = f"{possible_accuracy(win.state, dref, 0.9, 0) * 100:.2f}"
    warned_add = []
    real_w = _W.QMessageBox.warning
    _W.QMessageBox.warning = staticmethod(lambda *a, **k: warned_add.append(a[1:3]))

    def try_accuracy(text, answer, misses="0"):
        asked.clear()
        warned_add.clear()
        dlg.accepted_accuracy = None
        dlg.setResult(0)
        dlg.confirm_accuracy = lambda sug: asked.append(sug) or answer
        dlg.acc.setText(text)
        dlg.misses.setText(misses)
        dlg.accept_if_valid()
        return dlg.result(), dlg.accepted_accuracy

    try:
        r_yes = try_accuracy(short, True)
        yes_ok = (len(short) == 4 and r_yes[0] == 1 and abs(r_yes[1] - round(p95, 4)) < 1e-9
                  and asked == [f"{p95 * 100:.2f}"] and dlg.acc.text() == f"{p95 * 100:.2f}")
        r_no = try_accuracy("96854", False)
        no_ok = r_no == (0, None) and asked == ["100.00"]
        r_plain = try_accuracy(plain, True)
        plain_ok = r_plain[0] == 1 and asked == []
        r_nomiss = try_accuracy(plain, True, misses="")
        nomiss_ok = r_nomiss == (0, None) and warned_add and "number of misses" in warned_add[0][1]
        r_imp = try_accuracy("100.00", True, misses="3")
        imp_ok = r_imp == (0, None) and warned_add and warned_add[0][0] == "impossible play" \
            and "every other note great" in warned_add[0][1]
        r_ok3 = try_accuracy(f"{possible_accuracy(win.state, dref, 0.9, 3) * 100:.2f}", True, misses="3")
    finally:
        _W.QMessageBox.warning = real_w
    check(yes_ok and no_ok and plain_ok,
          "GUI: add-play asks 'did you mean XX.XX%?' (yes adds it, no cancels); plain values skip the question")
    check(nomiss_ok and imp_ok and r_ok3[0] == 1 and dlg.selection()[3] == 3,
          "GUI: add-play needs the misses and refuses an impossible accuracy / miss combination, with the reason")
    check(abs(dlg.selection()[2] - r_ok3[1]) < 1e-12, "GUI: add-play returns the confirmed accuracy and misses")
    dlg.close()
    from taiko_core import packages as _P
    from taiko_gui import tabs as _T
    seen = {}

    def fake_download(entry, kind, progress=None, cancelled=lambda: False):
        seen["base_open"] = win.state.base is not None
        raise _P.PackageError("simulated failure")

    real_dl, real_warn = _P.download_package, _T.QMessageBox.warning
    _P.download_package = fake_download
    _T.QMessageBox.warning = staticmethod(lambda *a, **k: seen.setdefault("warned", a[2] if len(a) > 2 else ""))
    try:
        win.updates.remote = {"format": 2, "packages": {"core": {"version": "x", "model_id": win.state.model_id,
                                                                 "model_format": 3, "size": 0, "parts": []}}}
        win.updates.download("core")
        wait_tasks()
    finally:
        _P.download_package, _T.QMessageBox.warning = real_dl, real_warn
    check(seen.get("base_open") is False and win.state.has_base and seen.get("warned") == "simulated failure",
          "GUI: package files are closed before an update replaces them, and reopened if it fails")
    win.plays.refresh()
    # speed: filling the visible plays table must not re-measure every row per cell
    import random as _random
    refs_all = [r for r, _ in win.state.search("")]
    picks = [_random.choice(refs_all) for _ in range(300)]
    win.state.record_plays([(r, 0, possible_accuracy(win.state, r, 0.95, 1), 1) for r in picks])
    old_play_id = win.state.user.add_play("base", 0, 0.9, beatmap_id=win.state.chart_info(picks[0])["beatmap_id"],
                                          label=chart_label_of(win.state, picks[0]))      # no miss count
    win.tabs.setCurrentWidget(win.plays)                      # switching tabs refreshes the shown tab
    QCoreApplication.processEvents()
    t0 = _time.time()
    win.plays.refresh()
    QCoreApplication.processEvents()
    dt = _time.time() - t0
    from PySide6.QtWidgets import QHeaderView as _QHV
    hdr = win.plays.table.horizontalHeader()
    check(dt < 1.0 and win.plays.table.rowCount() == win.state.user.count_plays()
          and hdr.sectionResizeMode(1) == _QHV.Stretch and hdr.sectionResizeMode(0) == _QHV.ResizeToContents
          and win.plays.table.updatesEnabled(),
          f"GUI: my plays with {win.plays.table.rowCount()} plays fills in {dt:.2f} s (was ~6 s for 200), column sizing kept")
    win.tabs.setCurrentWidget(win.recommend)
    ph = [win.plays.table.horizontalHeaderItem(c).text() for c in range(win.plays.table.columnCount())]
    pm = {win.plays.table.item(r, 2).text() for r in range(win.plays.table.rowCount())}
    check(ph == ["#", "chart", "mapper", "mods", "accuracy", "misses", "entered"] and pm and "" not in pm,
          "GUI: my plays has a mapper column, filled for every play, and a misses column")
    old_row = next(r for r in range(win.plays.table.rowCount())
                   if win.plays.table.item(r, 1).data(Qt.UserRole) == old_play_id)
    om = win.plays.table.item(old_row, 5)
    check(om.text() == "no miss count" and "not used for your skill" in om.toolTip()
          and "1 play without a miss count is left out" in win.plays.info.text(),
          "GUI: plays without a miss count are marked and explained")
    win.state.user.delete_plays([old_play_id])
    win.plays.refresh()
    # edit a play: mods (checkboxes) and accuracy
    pt = win.plays
    pt.table.clearSelection()
    pt.table.selectRow(0)
    pid = pt.table.item(0, 1).data(Qt.UserRole)
    seen_dlg = {}

    def fake_edit(dlg):
        dlg.mod_row.set_value(1024)                              # FL: has its own pack now
        dlg.update_ok()
        fl_ok = (1024 in dlg.available) == dlg.ok_button.isEnabled()      # beatmap 4 has no FL values
        dlg.available = [m for m in dlg.available if m != 1024]  # as for a chart without FL values
        dlg.update_ok()
        seen_dlg["fl_blocked"] = fl_ok and not dlg.ok_button.isEnabled() and "isn't available" in dlg.mods_note.text()
        dlg.mod_row.boxes[8].setChecked(True)                    # HD ...
        dlg.mod_row.boxes[1024].setChecked(False)
        dlg.mod_row.boxes[64].setChecked(True)                   # ... + DT = HDDT
        seen_dlg["hddt_ok"] = dlg.ok_button.isEnabled()
        dlg.confirm_accuracy = lambda sug: True
        seen_dlg["acc"] = possible_accuracy(win.state, dlg.ref, 0.95, 2)
        dlg.acc.setText(f"{seen_dlg['acc'] * 100:.2f}".replace(".", ""))   # shorthand -> XX.XX after confirmation
        dlg.misses.setText("")
        dlg.accept_if_valid()                                    # had a miss count: can't be emptied
        seen_dlg["empty_refused"] = dlg.result() != 1
        dlg.misses.setText("2")
        dlg.accept_if_valid()
        return dlg.result() == 1

    pt.exec_dialog = fake_edit
    real_w2 = _W.QMessageBox.warning
    _W.QMessageBox.warning = staticmethod(lambda *a, **k: seen_dlg.setdefault("warned", a[1:3]))
    try:
        pt.edit_play()
    finally:
        _W.QMessageBox.warning = real_w2
    del pt.exec_dialog
    edited = next(p for p in win.state.user.plays() if p["play_id"] == pid)
    check(seen_dlg.get("fl_blocked") and seen_dlg.get("hddt_ok") and edited["mods"] == 72
          and abs(edited["accuracy"] - round(seen_dlg["acc"], 4)) < 1e-12 and edited["misses"] == 2
          and seen_dlg.get("empty_refused") and "number of misses" in seen_dlg.get("warned", ("", ""))[1]
          and pt.edit_btn.text() == "edit play…" and pt.table.item(0, 3).text() == "HDDT",
          "GUI: editing a play changes its mods (checkboxes, only combinations the chart has), accuracy and misses")
    # ---- imported charts: per-mod progress, and adding/removing mod combinations
    from taiko_core.importer import import_files as _import_files
    osu_path = tmp / "imp" / "777001.osu"
    write_osu(osu_path, 777001, 1_000, 61_000)
    prog = []
    summ = _import_files([osu_path], win.state.ensure_comp(), win.state.model(), [0, 8, 16],
                         progress=lambda f, t: prog.append((f, t)))
    mod_steps = [t for f, t in prog if "/3)" in t]
    fr = [f for f, _ in prog]
    check(summ.added == 1 and len(mod_steps) == 3 and fr == sorted(fr) and "NM (1/3)" in mod_steps[0]
          and "HR (3/3)" in mod_steps[-1], "import: the progress bar advances for each mod combination")
    win.state.reload()
    ct = win.charts
    ct.refresh()
    import hashlib as _hl
    comp = win.state.comp
    cid = comp.find(file_md5=_hl.md5(osu_path.read_bytes()).hexdigest())[0]
    row = next(i for i in range(ct.table.rowCount()) if ct.table.item(i, 0).data(Qt.UserRole) == cid)
    seen_cm = {}

    def fake_mods_dialog(dlg, confirm=True):
        dlg.selector.boxes[8].setChecked(False)                  # remove HD (computed)
        dlg.selector.boxes[64].setChecked(True)                  # add DT
        seen_cm["summary"] = dlg.summary.text()
        asked = []
        dlg.confirm_remove = lambda removed: asked.append(list(removed)) or confirm
        dlg.accept_if_valid()
        seen_cm["asked"] = asked
        return dlg.result() == 1

    ct.exec_dialog = lambda dlg: fake_mods_dialog(dlg, confirm=False)
    ct.edit_mods(row)
    wait_tasks()
    unchanged = comp.mods_of(cid) == [0, 8, 16] and seen_cm["asked"] == [[8]]
    ct.exec_dialog = lambda dlg: fake_mods_dialog(dlg, confirm=True)
    ct.edit_mods(row)
    wait_tasks()
    del ct.exec_dialog
    changed = comp.mods_of(cid) == [0, 16, 64] and "compute: DT" in seen_cm["summary"] and "remove: HD" in seen_cm["summary"]
    from taiko_gui.widgets import ChartModsDialog as _CMD
    empty_dlg = _CMD("x", [0], True)
    empty_dlg.selector.boxes[0].setChecked(False)
    check(unchanged and changed and not empty_dlg.ok_button.isEnabled(),
          "my charts: double-click adds/removes mod combinations; removing computed ones asks first (no = nothing changes)")
    ch = [win.charts.table.horizontalHeaderItem(c).text() for c in range(win.charts.table.columnCount())]
    check(ch[:2] == ["chart", "mapper"], "GUI: my charts has a mapper column")
    # drag and drop onto 'my charts' (2026-12-07)
    from PySide6.QtCore import QMimeData as _QMime, QPoint as _QPoint, QPointF as _QPF, QUrl as _QUrl
    from PySide6.QtGui import QDragEnterEvent as _QDragEnter, QDropEvent as _QDrop
    from taiko_gui import tabs as _TD

    dropdir = tmp / "dropped"
    (dropdir / "sub").mkdir(parents=True)
    write_osu(dropdir / "777002.osu", 777002, 1_000, 41_000)
    (dropdir / "sub" / "pack.OSZ").write_bytes(b"not really a zip")
    (dropdir / "notes.txt").write_text("x")
    single = tmp / "777003.osu"
    write_osu(single, 777003, 1_000, 31_000)
    mime = _QMime()
    mime.setUrls([_QUrl.fromLocalFile(str(dropdir)), _QUrl.fromLocalFile(str(single)),
                  _QUrl("https://example.com/x.osu")])
    found = _TD.dropped_chart_files(mime)
    plain = _QMime()
    plain.setText("hello")
    enter = _QDragEnter(_QPoint(5, 5), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    ct.dragEnterEvent(enter)
    enter_bad = _QDragEnter(_QPoint(5, 5), Qt.CopyAction, plain, Qt.LeftButton, Qt.NoModifier)
    ct.dragEnterEvent(enter_bad)
    check(ct.acceptDrops() and found == [str(dropdir / "777002.osu"), str(dropdir / "sub" / "pack.OSZ"), str(single)]
          and enter.isAccepted() and not enter_bad.isAccepted() and "drop .osu / .osz" in ct.status.text(),
          "my charts: dropped .osu/.osz files and folders (subfolders too) are recognized; other data isn't accepted")
    infos = []
    real_info = _TD.QMessageBox.information
    _TD.QMessageBox.information = staticmethod(lambda *a, **k: infos.append(a[2]))
    try:
        ct.dropEvent(_QDrop(_QPF(5, 5), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))
        wait_tasks()
    finally:
        _TD.QMessageBox.information = real_info
    comp2 = win.state.comp
    got = [comp2.find(file_md5=_hl.md5(f.read_bytes()).hexdigest()) for f in (dropdir / "777002.osu", single)]
    check(all(got) and infos and "2 chart(s) imported" in infos[0] and "pack.OSZ" in infos[0],
          "my charts: dropping them imports the charts like the import button (a broken .osz is reported)")
    from taiko_gui.worker import ProgressDialog, breakable
    pd = ProgressDialog("importing charts", True, win)
    pd.show()
    w0 = pd.width()
    long_name = "Some Artist feat. Another Artist - " + "VeryLongTitleWithoutAnySpaces" * 4 + " (Mapper) [Inner Oni of Doom]"
    pd.setLabelText(f"importing charts\n{long_name}.osu\nHDDT (3/18)")
    QCoreApplication.processEvents()
    screen_w = pd.screen().availableGeometry().width()
    lay = pd.layout()
    fits = lay.totalHeightForWidth(pd.width()) <= pd.height() if lay.hasHeightForWidth() else True
    w1 = pd.width()
    pd.setLabelText("importing charts\nshort.osu")
    check(w1 > w0 and w1 <= int(screen_w * 0.8) + 1 and fits and pd.width() == w1 and "\u200b" in breakable(long_name)
          and breakable("short text") == "short text",
          "import progress window: grows (up to 80% of the screen) and wraps long names so nothing is cut off")
    pd.hide()
    pd.deleteLater()
    check(win.recommend.priority.itemText(0) == "none (target weakness)" and win.recommend.priority.itemData(0) is None,
          "GUI: the default skill priority reads 'none (target weakness)'")
    check(win.plays.table.rowCount() == win.state.user.count_plays(), "GUI: plays tab lists every play")
    win.charts.refresh()
    win.updates.refresh()
    check("ranked charts: 2026.11.1" in win.updates.installed.text() and
          "data.ppy.sh" in win.updates.installed.text(), "GUI: updates tab shows installed versions and the data credit")
    up = win.updates
    from taiko_core import packages as _PK
    rows = {up.table.item(i, 0).data(Qt.UserRole): i for i in range(up.table.rowCount())}
    tick = lambda k: up.table.item(rows[k], 0).checkState() == Qt.Checked                 # noqa: E731
    check(list(rows) == _PK.all_kinds() and tick("core") and not (up.table.item(rows["core"], 0).flags() & Qt.ItemIsEnabled)
          and all(tick(k) for k in _PK.MOD_KINDS) and tick("importer")
          and up.table.item(rows["mods_HD"], 2).text() == "2026.11.1",
          "GUI: downloads list: core (always, can't be unticked), the 36 mod packs, the importer (all installed here)")
    check(up.table.item(rows["mods_HDDT"], 1).text().endswith("· common") and "common" not in up.table.item(rows["mods_FL"], 1).text()
          and "all 36" in up.installed.text(), "GUI: the 8 common mod packs are marked; 'mod combinations: all 36'")
    # a new release offers version 2026.12.1 of everything
    entries = {k: {"version": "2026.12.1", "model_id": "new", "model_format": 3, "size": 100 * 2**20, "parts": []}
               for k in _PK.all_kinds()}
    up.remote = {"format": 2, "app": {"version": "0.0.1"}, "packages": entries}
    up.fill_table()
    up.table.item(rows["mods_EZ"], 0).setCheckState(Qt.Unchecked)
    up.table.item(rows["importer"], 0).setCheckState(Qt.Unchecked)
    get, remove = up.plan()
    check(get == ["core"] + [k for k in _PK.MOD_KINDS if k != "mods_EZ"] and remove == ["mods_EZ", "importer"]
          and "3,600 MB" in up.summary.text() and "to remove" in up.summary.text() and up.apply_btn.isEnabled(),
          "GUI: unticking EZ and the importer: download the core and the 35 other mod packs (3,600 MB), remove those two")
    up.none_btn.click()
    get_n, remove_n = up.plan()
    text_none = up.summary.text()
    up.common_btn.click()
    get_c, remove_c = up.plan()
    up.all_btn.click()
    get_a, remove_a = up.plan()
    check(get_n == ["core"] and len(remove_n) == 37 and "to remove: 37 packages" in text_none
          and get_c == ["core"] + _PK.COMMON_KINDS and len(remove_c) == 29 and "importer" in remove_c
          and get_a == ["core"] + list(_PK.MOD_KINDS) and remove_a == ["importer"] and not tick("importer"),
          "GUI: quick ticks: none / common (8) / all (36) mod packs; the importer pack keeps its tick")
    up.state.installed_version = lambda k: None                                       # as on a fresh install
    fresh = [k for k in _PK.all_kinds() if up.default_tick(k)]
    del up.state.installed_version
    check(fresh == ["core"] + _PK.COMMON_KINDS, "GUI: on a fresh install the core and the 8 common mod packs are ticked")
    # an installed core whose star scale is of the older kind (98% accuracy): percentiles, and the same
    # version of the core is offered again
    same = {k: {"version": "2026.11.1", "model_id": win.state.model_id, "model_format": 3, "size": 2**20, "parts": []}
            for k in _PK.all_kinds()}
    up.remote = {"format": 2, "app": {"version": "0.0.1"}, "packages": same}
    sc_inst = _PK.package_dir(_PK.CORE) / "star_scale.json"
    good_scale = sc_inst.read_text(encoding="utf-8")
    old = json.loads(good_scale)
    old["meta"] = {"target_accuracy": 0.98, "kind": "star_scale"}
    sc_inst.write_text(json.dumps(old), encoding="utf-8")
    win.state.reload()
    stale = (win.state.star_scale is None and win.state.star_scale_outdated and win.state.skill_display == "percentiles"
             and up.needs_download("core") and "older neo ★ scale" in up.installed_text("core")
             and not up.needs_download("mods_HD"))
    sc_inst.write_text(good_scale, encoding="utf-8")
    win.state.reload()
    check(stale and win.state.star_scale is not None and not win.state.star_scale_outdated
          and not up.needs_download("core") and up.installed_text("core") == "2026.11.1",
          "GUI: a core with a star scale of the older kind shows percentiles and is offered for download again")
    up.remote = None
    up._ticks.clear()
    up.fill_table()
    # Unicode preference
    rt.get_recommendations(confirm=False)
    wait_tasks()
    info0 = rt.recs[0]["info"]
    win.state.base.core.close()
    import sqlite3 as _sq3
    con = _sq3.connect(_PK.package_dir("core") / "charts.sqlite")
    con.execute("UPDATE charts SET artist_unicode = 'ユニコード' WHERE chart_id = ?", (info0["chart_id"],))
    con.commit()
    con.close()
    win.state.reload()
    rt.recs[0]["info"] = win.state.chart_info(rt.recs[0]["ref"])
    up.unicode_box.setChecked(True)
    QCoreApplication.processEvents()
    uni_btn = rt.table.cellWidget(0, rt.COL_CHART).text()
    rt.table.cellWidget(0, rt.COL_CHART).click()
    from PySide6.QtGui import QGuiApplication as _QGA2
    copied = _QGA2.clipboard().text()
    up.unicode_box.setChecked(False)
    QCoreApplication.processEvents()
    check(uni_btn.startswith("ユニコード - ") and copied.startswith(info0["artist"])
          and rt.table.cellWidget(0, rt.COL_CHART).text().startswith(info0["artist"])
          and win.state.prefer_unicode is False and "Unicode" in up.unicode_box.text(),
          "GUI: Unicode toggle (downloads tab): names shown in Unicode, the copied search text stays ASCII")
    check(win.windowTitle().startswith("osu!taiko recommender"), "GUI: window title 'osu!taiko recommender'")
    from taiko_gui.main_window import rank_dialog
    rd = rank_dialog(win, 12345)
    txt = rd.labelText()
    check(rd.intValue() == 12345 and "rough estimate" in txt and "my plays" in txt and "represent your true skill" in txt
          and all(lab.wordWrap() for lab in rd.findChildren(_QLabel)),
          "GUI: pp rank window explains it's a rough estimate and suggests adding representative plays")
    rd.show()
    QCoreApplication.processEvents()
    rd.grab().save(str(tmp / "rank.png"))
    rd.close()
    import main as _main
    ic = _main.app_icon()
    sizes = {(sz.width(), sz.height()) for sz in ic.availableSizes()}
    check(not ic.isNull() and (16, 16) in sizes and (256, 256) in sizes, "GUI: app icon loads with small and large sizes")
    from PIL import Image as _Image
    meta = {k for f in ("icon.png", "icon.ico") for k in _Image.open(_main.ICON_DIR / f).info if k not in ("sizes", "dpi")}
    check(not meta, "GUI: icon files carry no embedded metadata (e.g. generation text)")
    from taiko_gui.widgets import SKILL_TITLES as _ST
    check(_ST["percentiles"] == "your skill (percentile among all plays by the top 10,000 players)"
          and rt.skill.heading.text() == _ST[win.state.skill_display],
          "GUI: skill panel says percentiles are among all plays by the top 10,000 players")
    win.close()


def main():
    tmp = Path(tempfile.mkdtemp(prefix="taikoskill_test_"))
    try:
        test_mods()
        test_curve()
        test_quantiles()
        test_starscale()
        test_skill()
        test_recommend_math()
        test_chartdb(tmp)
        test_old_user_data(tmp)
        test_replace_dir(tmp)
        test_ssl_context()
        test_git_setup(tmp)
        try:
            import torch  # noqa: F401
        except ImportError:
            print("(torch not installed: builder checks skipped)")
        else:
            test_notenet_vs_torch()
            _, rel, versions = test_end_to_end(tmp)
            test_app_state(tmp, rel, versions)
            test_private_downloads(tmp, rel, versions)
            test_privacy(tmp)
            test_gui(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
