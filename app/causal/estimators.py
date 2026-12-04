"""Cross-sectional causal estimators of the effect of adopting renewable electricity on adopters (the ATT).

All estimate the same thing: how much lower are adopters' log emissions intensity than it would have been without adopting?
They differ in WHAT THEY ASSUME, which is the lesson:

  naive            adopters vs non-adopters. Assumes adoption is as good as random. It is not.
  regression       linear outcome model with the treatment as a coefficient. Assumes the outcome is linear in the covariates.
  imputation       fit the no-treatment outcome model on non-adopters only, predict what adopters WOULD have done.
  matching         pair each adopter with the non-adopter(s) most like it by propensity score; compare. Needs overlap.
  IPW              reweight non-adopters to look like adopters (odds weights e/(1-e)). Needs a good propensity model.
  AIPW             doubly robust: correct if EITHER the propensity model or the outcome model is right (not necessarily both).

Every one of them assumes "no unmeasured confounding given X": nothing unobserved drives both adoption and emissions. None can
test that. When it is false they all fail, and more data does not help. e_value() says how strong the unmeasured confounder
would have to be to explain the estimate away.

Estimates are on the LOG intensity scale (log(Y1) - log(Y0)); -0.10 is about a 9.5% reduction. Uncertainty: bootstrap by resampling
plants within adopters and within non-adopters and re-running EVERYTHING, including the propensity model.
"""
import math
import warnings

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold

EPS = 0.02                          # propensities are clipped to [EPS, 1-EPS]: extreme weights are where IPW breaks


def _check(t, y):
    t, y = np.asarray(t, dtype=int), np.asarray(y, dtype=float)
    if len(t) != len(y):
        raise ValueError("t and y differ in length")
    if t.sum() == 0 or t.sum() == len(t):
        raise ValueError("need both adopters and non-adopters")
    if not np.isfinite(y).all():
        raise ValueError("outcome contains NaN or infinity")
    return t, y


def fit_propensity(X, t, C=1.0):
    """Regularised logistic regression -> P(adopt | X), clipped away from 0 and 1."""
    m = LogisticRegression(C=C, max_iter=2000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(X, t)
    return np.clip(m.predict_proba(X)[:, 1], EPS, 1 - EPS)


def _ridge(alpha=3.0):
    return Ridge(alpha=alpha)


def _gbm():
    return GradientBoostingRegressor(n_estimators=120, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0)


OUTCOME_MODELS = {"ridge": _ridge, "gbm": _gbm}


# ------------------------------------------------------------------------------------------------ point estimators
def naive(y, t):
    t, y = _check(t, y)
    return float(y[t == 1].mean() - y[t == 0].mean())


def regression(X, y, t):
    """Coefficient on the treatment in OLS of y on [t, X] (a constant effect is assumed)."""
    t, y = _check(t, y)
    A = np.column_stack([np.ones(len(y)), t, X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(beta[1])


def imputation(X, y, t, model="ridge"):
    """ATT = mean over adopters of [y - mu0(x)], mu0 learned from non-adopters only."""
    t, y = _check(t, y)
    m = OUTCOME_MODELS[model]()
    m.fit(X[t == 0], y[t == 0])
    return float(np.mean(y[t == 1] - m.predict(X[t == 1])))


def matching(X, y, t, k=1, caliper_sd=0.25, ps=None):
    """Nearest-neighbour propensity matching WITH replacement and a caliper. Returns (estimate, info).
    Adopters with no control within the caliper are dropped (and counted): extrapolating there would be guessing."""
    t, y = _check(t, y)
    ps = fit_propensity(X, t) if ps is None else ps
    logit = np.log(ps / (1 - ps))
    cal = caliper_sd * logit.std()
    treated, controls = np.where(t == 1)[0], np.where(t == 0)[0]
    diffs, used = [], {}
    for i in treated:
        d = np.abs(logit[controls] - logit[i])
        order = np.argsort(d, kind="stable")[:k]
        order = [o for o in order if d[o] <= cal]
        if not order:
            continue
        for o in order:
            used[controls[o]] = used.get(controls[o], 0) + 1
        diffs.append(y[i] - np.mean([y[controls[o]] for o in order]))
    if not diffs:
        raise ValueError("no adopter has a comparable non-adopter inside the caliper")
    info = {"matched": len(diffs), "dropped": int(len(treated) - len(diffs)), "unique_controls": len(used),
            "max_control_reuse": max(used.values()), "caliper_logit": float(cal)}
    return float(np.mean(diffs)), info


def ipw(X, y, t, ps=None):
    """Hajek-normalised ATT weights: adopters weight 1, non-adopters e/(1-e). Returns (estimate, effective sample size of controls)."""
    t, y = _check(t, y)
    ps = fit_propensity(X, t) if ps is None else ps
    w = ps[t == 0] / (1 - ps[t == 0])
    est = y[t == 1].mean() - float(np.sum(w * y[t == 0]) / np.sum(w))
    ess = float(np.sum(w) ** 2 / np.sum(w ** 2))
    return float(est), ess


def aipw(X, y, t, model="ridge", folds=5, seed=0, ps=None):
    """Cross-fitted doubly robust ATT. Nuisances are fitted on other folds, so a flexible learner cannot overfit its own answer."""
    t, y = _check(t, y)
    n = len(y)
    mu0, e = np.zeros(n), np.zeros(n)
    kf = KFold(n_splits=min(folds, max(2, int(min(t.sum(), (1 - t).sum())))), shuffle=True, random_state=seed)
    for tr, te in kf.split(X):
        if t[tr].sum() == 0 or t[tr].sum() == len(tr):
            raise ValueError("a training fold has no adopters or no non-adopters")
        ctrl = tr[t[tr] == 0]
        m = OUTCOME_MODELS[model]()
        m.fit(X[ctrl], y[ctrl])
        mu0[te] = m.predict(X[te])
        e[te] = _predict_ps(X[tr], t[tr], X[te])
    n1 = t.sum()
    resid = y - mu0
    return float((resid[t == 1].sum() - np.sum(e[t == 0] / (1 - e[t == 0]) * resid[t == 0])) / n1)


def _predict_ps(Xtr, ttr, Xte, C=1.0):
    m = LogisticRegression(C=C, max_iter=2000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(Xtr, ttr)
    return np.clip(m.predict_proba(Xte)[:, 1], EPS, 1 - EPS)


# -------------------------------------------------------------------------------------------------- diagnostics
def smd(X, t, w=None):
    """Standardised mean difference per covariate (adopters minus non-adopters, over the pooled sd), optionally weighting
    non-adopters. |SMD| < 0.1 is the usual 'balanced' rule of thumb."""
    t = np.asarray(t, dtype=int)
    X = np.asarray(X, dtype=float)
    a, b = X[t == 1], X[t == 0]
    pooled = np.sqrt((a.var(axis=0, ddof=1) + b.var(axis=0, ddof=1)) / 2)
    pooled[pooled == 0] = 1.0
    if w is None:
        mb = b.mean(axis=0)
    else:
        w = np.asarray(w, dtype=float)
        mb = (w[:, None] * b).sum(axis=0) / w.sum()
    return (a.mean(axis=0) - mb) / pooled


def overlap(ps, t):
    """Propensity ranges per group and the share of adopters outside the non-adopters' range (where nothing comparable exists)."""
    t = np.asarray(t, dtype=int)
    lo, hi = ps[t == 0].min(), ps[t == 0].max()
    out = float(np.mean((ps[t == 1] < lo) | (ps[t == 1] > hi)))
    return {"adopters": [float(ps[t == 1].min()), float(ps[t == 1].max())], "non_adopters": [float(lo), float(hi)],
            "adopters_outside_control_range": out}


def e_value(effect_log, se_log=None):
    """VanderWeele-Ding E-value. Treat exp(|effect|) as a risk ratio; the E-value is the minimum strength of association an
    unmeasured confounder would need with BOTH treatment and outcome (beyond measured covariates) to explain the effect away.
    Returns (point, bound-nearest-null or None). Larger = more robust; 1 = no confounding needed."""
    def ev(rr):
        rr = max(rr, 1.0 / rr)
        return rr + math.sqrt(rr * (rr - 1.0))
    point = ev(math.exp(abs(effect_log)))
    bound = None
    if se_log is not None:
        lo, hi = effect_log - 1.96 * se_log, effect_log + 1.96 * se_log
        bound = 1.0 if lo <= 0.0 <= hi else ev(math.exp(min(abs(lo), abs(hi))))
    return point, bound


# ---------------------------------------------------------------------------------------------------- bootstrap
def bootstrap(fn, t, B=200, seed=0, alpha=0.05):
    """Stratified bootstrap over plants. `fn(idx) -> float` re-runs the whole estimator on resampled rows.
    -> dict(se, lo, hi, failures). Failed resamples (a degenerate draw) are counted, not hidden."""
    t = np.asarray(t, dtype=int)
    rng = np.random.default_rng(seed)
    i1, i0 = np.where(t == 1)[0], np.where(t == 0)[0]
    vals, fails = [], 0
    for _ in range(B):
        idx = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
        try:
            v = float(fn(idx))
        except (ValueError, np.linalg.LinAlgError):
            fails += 1
            continue
        if np.isfinite(v):
            vals.append(v)
        else:
            fails += 1
    if len(vals) < max(20, B // 2):
        raise ValueError("too many failed bootstrap resamples to report an interval")
    vals = np.array(vals)
    return {"se": float(vals.std(ddof=1)), "lo": float(np.quantile(vals, alpha / 2)), "hi": float(np.quantile(vals, 1 - alpha / 2)),
            "failures": fails, "draws": len(vals)}
