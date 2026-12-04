"""Difference-in-differences for staggered adoption, written from the definitions.

Idea: adopters and non-adopters may differ in LEVEL (greener plants adopt), and that is fine, as long as they would have moved in
PARALLEL without the treatment. So compare each adopter's change over time with the change of plants that never adopted.

  ATT(g, e)   cohort g (adopted in month g), event time e (months since adoption): the cohort's change from its pre-period
              reference (mean of months g-6 .. g-1) to month g+e, minus the same change for never-adopters.
  ATT(e)      cohorts averaged by size. Plotted as an event study: flat near zero before adoption is what parallel trends predicts.
  headline    mean of ATT(e) for e = 3..11 (after the 3-month ramp-up).
  pre-trend   ATT(e) for e = -12..-7 (outside the reference window) should be ~0. A non-zero SLOPE before adoption means adopters
              were already improving, so parallel trends fails and the headline is biased: pretrend_adjusted() extrapolates that
              slope and subtracts it (an assumption, labelled as one: the pre-trend would have continued linearly).
  TWFE        the textbook two-way fixed-effects regression, included to show that it can differ from the careful estimator when
              treatment timing is staggered (it uses already-adopted plants as controls).

Outcome: monthly log regulated intensity with sector x calendar-month means removed (from never-adopters only).
Uncertainty: bootstrap over PLANTS (never over months: a plant's months are correlated, which makes naive standard errors far
too small).
"""
import numpy as np

REF = 6
PRE = 12
POST = 12
RAMP = 3
HEADLINE = range(RAMP, POST)                    # event times 3..11
PLACEBO = range(-PRE, -REF)                     # event times -12..-7


def _check(Y, g):
    Y, g = np.asarray(Y, dtype=float), np.asarray(g, dtype=int)
    if Y.ndim != 2 or len(g) != Y.shape[0]:
        raise ValueError("Y must be plants x months with one adoption month (or -1) per plant")
    if not np.isfinite(Y).all():
        raise ValueError("outcome contains NaN or infinity")
    return Y, g


def event_study(Y, g, events=None):
    """-> dict event_time -> ATT(e), and dict (g, e) -> ATT(g, e). Cohorts without both adopters and never-adopters, or without the
    needed months, are skipped (not guessed)."""
    Y, g = _check(Y, g)
    T = Y.shape[1]
    never = g < 0
    if never.sum() == 0:
        raise ValueError("difference-in-differences here needs plants that never adopt")
    events = list(range(-PRE, POST)) if events is None else list(events)
    gt, weights = {}, {}
    for coh in np.unique(g[g >= 0]):
        if coh - PRE < 0 or coh >= T:
            continue                                  # no clean pre-period, or the adoption month is not in the data
        mem = g == coh
        ref_t = Y[mem, coh - REF:coh].mean(axis=1)
        ref_c = Y[never, coh - REF:coh].mean(axis=1)
        for e in events:
            col = coh + e
            if col < 0 or col >= T:
                continue
            gt[(int(coh), e)] = float((Y[mem, col] - ref_t).mean() - (Y[never, col] - ref_c).mean())
            weights[(int(coh), e)] = int(mem.sum())
    if not gt:
        raise ValueError("no adopting cohort has the months needed (12 before, some after)")
    by_e = {}
    for e in events:
        cells = [(k, w) for k, w in weights.items() if k[1] == e]
        if cells:
            by_e[e] = float(sum(gt[k] * w for k, w in cells) / sum(w for _, w in cells))
    return by_e, gt


def headline(by_e):
    vals = [by_e[e] for e in HEADLINE if e in by_e]
    if not vals:
        raise ValueError("no post-adoption months available")
    return float(np.mean(vals))


def pretrend(by_e):
    """-> (placebo mean over e=-12..-7, slope per month over e=-12..-1)."""
    plc = [by_e[e] for e in PLACEBO if e in by_e]
    es = [e for e in range(-PRE, 0) if e in by_e]
    if not plc or len(es) < 4:
        raise ValueError("not enough pre-adoption months")
    slope = float(np.polyfit(es, [by_e[e] for e in es], 1)[0])
    return float(np.mean(plc)), slope


def pretrend_adjusted(by_e):
    """Headline minus the pre-trend extrapolated linearly to the post window. Centre of the reference window is -3.5."""
    h = headline(by_e)
    _, slope = pretrend(by_e)
    mid = float(np.mean([e for e in HEADLINE if e in by_e]))
    return h - slope * (mid - (-(REF + 1) / 2.0))


def twfe(Y, g):
    """Two-way fixed-effects coefficient on D_it = 1[t >= g_i + RAMP], via double demeaning (balanced panel)."""
    Y, g = _check(Y, g)
    n, T = Y.shape
    D = np.zeros((n, T))
    for i, gi in enumerate(g):
        if gi >= 0:
            D[i, min(gi + RAMP, T):] = 1.0
    def dm(M):
        return M - M.mean(axis=1, keepdims=True) - M.mean(axis=0, keepdims=True) + M.mean()
    d, y = dm(D), dm(Y)
    den = float((d * d).sum())
    if den <= 0:
        raise ValueError("no variation in treatment")
    return float((d * y).sum() / den)


def bootstrap(Y, g, fn, B=200, seed=0, alpha=0.05):
    """Resample plants (adopters and never-adopters separately). fn(Y, g) -> float. -> dict(se, lo, hi, failures)."""
    Y, g = _check(Y, g)
    rng = np.random.default_rng(seed)
    i1, i0 = np.where(g >= 0)[0], np.where(g < 0)[0]
    vals, fails = [], 0
    for _ in range(B):
        idx = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
        try:
            v = float(fn(Y[idx], g[idx]))
        except (ValueError, np.linalg.LinAlgError):
            fails += 1
            continue
        vals.append(v) if np.isfinite(v) else None
        fails += 0 if np.isfinite(v) else 1
    if len(vals) < max(20, B // 2):
        raise ValueError("too many failed bootstrap resamples to report an interval")
    vals = np.array(vals)
    return {"se": float(vals.std(ddof=1)), "lo": float(np.quantile(vals, alpha / 2)), "hi": float(np.quantile(vals, 1 - alpha / 2)),
            "failures": fails, "draws": len(vals)}


def headline_of(Y, g):
    return headline(event_study(Y, g)[0])


def adjusted_of(Y, g):
    return pretrend_adjusted(event_study(Y, g)[0])
