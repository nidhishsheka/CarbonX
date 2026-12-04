"""Who benefits most? Heterogeneous treatment effects with a cross-fitted doubly robust learner.

Method (the DR-learner of Kennedy 2023, not Athey-Wager's causal forest; honest about the name):
  1. Cross-fit nuisances: for each fold, fit mu0(x), mu1(x) (outcome models) and e(x) (propensity) on the OTHER folds.
  2. Doubly robust pseudo-outcome for every plant:
         phi = mu1 - mu0 + T (y - mu1)/e - (1-T)(y - mu0)/(1-e)
     its expectation given x equals the treatment effect tau(x) if either nuisance model is right.
  3. Regress phi on the effect modifiers with a forest, cross-fitted again so each plant's tau_hat comes from a model that never saw it.
  4. Calibration (best linear predictor): regress phi on [1, tau_hat - mean]. A slope near 1 means the predicted differences are
     real; a slope near 0 means there is no detectable heterogeneity and tau_hat is noise. This is the test that stops us from
     reporting a beautiful ranking of plants that means nothing.

Small samples make this hard; the output includes that evidence (calibration slope with a standard error), not just a ranking.
"""
import warnings

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

from .estimators import EPS, OUTCOME_MODELS


def pseudo_outcomes(X, y, t, model="ridge", folds=5, seed=0):
    """-> (phi, mu0, mu1, e) all cross-fitted. Needs enough adopters in every training fold."""
    X, y, t = np.asarray(X, float), np.asarray(y, float), np.asarray(t, int)
    n = len(y)
    mu0, mu1, e = np.zeros(n), np.zeros(n), np.zeros(n)
    kf = KFold(n_splits=min(folds, max(2, int(min(t.sum(), (1 - t).sum()) // 3))), shuffle=True, random_state=seed)
    for tr, te in kf.split(X):
        a, b = tr[t[tr] == 1], tr[t[tr] == 0]
        if len(a) < 3 or len(b) < 3:
            raise ValueError("a training fold has too few adopters or non-adopters")
        m1, m0 = OUTCOME_MODELS[model](), OUTCOME_MODELS[model]()
        m1.fit(X[a], y[a])
        m0.fit(X[b], y[b])
        mu1[te], mu0[te] = m1.predict(X[te]), m0.predict(X[te])
        lr = LogisticRegression(C=1.0, max_iter=2000)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lr.fit(X[tr], t[tr])
        e[te] = np.clip(lr.predict_proba(X[te])[:, 1], EPS, 1 - EPS)
    phi = mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e)
    return phi, mu0, mu1, e


def fit_cate(M, phi, folds=5, seed=0, leaf=8, trees=300):
    """Cross-fitted forest of phi on modifiers M -> out-of-fold tau_hat, plus a model refit on everything for the importances."""
    M, phi = np.asarray(M, float), np.asarray(phi, float)
    n = len(phi)
    oof = np.zeros(n)
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed + 1)
    for tr, te in kf.split(M):
        rf = RandomForestRegressor(n_estimators=trees, min_samples_leaf=leaf, max_features=0.6, random_state=seed, n_jobs=1)
        rf.fit(M[tr], phi[tr])
        oof[te] = rf.predict(M[te])
    full = RandomForestRegressor(n_estimators=trees, min_samples_leaf=leaf, max_features=0.6, random_state=seed, n_jobs=1).fit(M, phi)
    return oof, full


def calibration(phi, tau_hat):
    """Best-linear-predictor test. -> dict(ate, slope, slope_se, z). Heterogeneity is 'detected' when slope > 0 by ~2 SE."""
    phi, tau_hat = np.asarray(phi, float), np.asarray(tau_hat, float)
    d = tau_hat - tau_hat.mean()
    A = np.column_stack([np.ones(len(phi)), d])
    beta, *_ = np.linalg.lstsq(A, phi, rcond=None)
    r = phi - A @ beta
    bread = np.linalg.inv(A.T @ A)
    meat = A.T @ (A * (r ** 2)[:, None])
    V = bread @ meat @ bread * len(phi) / max(1, len(phi) - 2)                # HC1
    se = float(np.sqrt(V[1, 1]))
    return {"ate": float(beta[0]), "slope": float(beta[1]), "slope_se": se, "z": float(beta[1] / se) if se > 0 else float("nan")}


def importances(full, M, phi, names, repeats=10, seed=0):
    """Permutation importance: how much worse does the effect model fit if a modifier is scrambled?"""
    rng = np.random.default_rng(seed)
    base = float(np.mean((phi - full.predict(M)) ** 2))
    out = {}
    for j, nme in enumerate(names):
        worse = []
        for _ in range(repeats):
            Mp = M.copy()
            Mp[:, j] = rng.permutation(Mp[:, j])
            worse.append(float(np.mean((phi - full.predict(Mp)) ** 2)) - base)
        out[nme] = float(np.mean(worse))
    tot = sum(max(v, 0) for v in out.values()) or 1.0
    return {k: max(v, 0) / tot for k, v in out.items()}


def rank_quality(tau_hat, truth):
    """Pearson r, Spearman rho and RMSE vs a constant-effect baseline, on plants whose true effect is known."""
    a, b = np.asarray(tau_hat, float), np.asarray(truth, float)
    r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    ra, rb = a.argsort().argsort(), b.argsort().argsort()
    rho = float(np.corrcoef(ra, rb)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    return {"pearson": r, "spearman": rho, "rmse": float(np.sqrt(np.mean((a - b) ** 2))),
            "rmse_constant": float(np.sqrt(np.mean((b.mean() - b) ** 2)))}
