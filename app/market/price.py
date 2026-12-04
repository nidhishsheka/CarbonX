"""Price and demand models for the carbon-credit market.

Three separate questions, three separate models, each graded against a baseline that costs nothing:

  1. Where is the price going?   Next-day / multi-day log-return forecast: ridge regression on lagged returns, momentum, deviation
                                 from a moving average, quarter-cycle phase and volume. Baseline: random walk (tomorrow = today).
                                 The model is only allowed to speak if it beats the random walk in a walk-forward backtest.
  2. How wild will it be?        EWMA volatility (RiskMetrics, lambda 0.94) and a two-regime classifier with hysteresis. Intervals are
                                 volatility-scaled: standardised residuals from the backtest, multiplied by the forecast volatility.
  3. How does demand react?      Price elasticity of demand by OLS and by two-stage least squares (2SLS). Price is endogenous (it
                                 responds to demand shocks), so OLS is biased; an instrument that moves price but not demand repairs it.
                                 With no instrument available, only OLS is possible and the result is labelled as likely biased.
"""
import math

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

LAMBDA = 0.94
MIN_TRAIN = 120
FEATURES = ["r1", "r2", "r3", "r5_mean", "r20_mean", "dev20", "vol_ewma", "phase_sin", "phase_cos", "dlogq"]
DEADLINE_PERIOD = 90


# ------------------------------------------------------------------------------------------------ volatility
def ewma_vol(returns, lam=LAMBDA, init=None):
    """Exponentially weighted volatility ESTIMATE AVAILABLE AT THE END of each day (uses returns up to and including that day)."""
    r = np.asarray(returns, dtype=float)
    out = np.empty(len(r))
    var = float(np.var(r[:20])) if init is None and len(r) >= 20 else float(init if init is not None else r[0] ** 2 + 1e-12)
    for i, x in enumerate(r):
        var = lam * var + (1 - lam) * x * x
        out[i] = math.sqrt(var)
    return out


def classify_regimes(vol, enter=1.6, leave=1.2):
    """Two-state regime with hysteresis around the median volatility: turbulent when vol > enter*median, calm again below leave*median."""
    vol = np.asarray(vol, dtype=float)
    med = float(np.median(vol))
    state, out = 0, np.zeros(len(vol), dtype=int)
    for i, v in enumerate(vol):
        if state == 0 and v > enter * med:
            state = 1
        elif state == 1 and v < leave * med:
            state = 0
        out[i] = state
    return out


# ----------------------------------------------------------------------------------------------------- features
def build_frame(daily, price_col="vwap", qty_col="qty"):
    """Daily frame with features known at the END of each day and the next-day log return as target. Days with no trades are carried forward."""
    d = daily.copy().reset_index(drop=True)
    d[price_col] = d[price_col].ffill()
    d[qty_col] = d[qty_col].fillna(0.0)
    if d[price_col].isna().any() or (d[price_col] <= 0).any():
        raise ValueError("price series needs at least one positive price at the start")
    lp = np.log(d[price_col].to_numpy())
    r = np.diff(lp, prepend=lp[0])
    f = pd.DataFrame({"day": d["day"].to_numpy() if "day" in d else np.arange(len(d)), "logp": lp, "r": r})
    f["r1"], f["r2"], f["r3"] = f.r, f.r.shift(1), f.r.shift(2)
    f["r5_mean"], f["r20_mean"] = f.r.rolling(5).mean(), f.r.rolling(20).mean()
    f["dev20"] = f.logp - f.logp.rolling(20).mean()
    f["vol_ewma"] = ewma_vol(r)
    day = f["day"].to_numpy()
    f["phase_sin"], f["phase_cos"] = np.sin(2 * np.pi * day / DEADLINE_PERIOD), np.cos(2 * np.pi * day / DEADLINE_PERIOD)
    lq = np.log1p(d[qty_col].to_numpy())
    f["dlogq"] = pd.Series(lq).diff().fillna(0.0).to_numpy()
    f["target"] = f.r.shift(-1)                                      # the NEXT day's return
    f["ready"] = f[FEATURES].notna().all(axis=1)
    return f


# ------------------------------------------------------------------------------------------------- forecasting
def _fit(X, y, alpha=30.0):
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-12] = 1.0
    m = Ridge(alpha=alpha).fit((X - mu) / sd, y)
    return m, mu, sd


def _predict(model, X):
    m, mu, sd = model
    return m.predict((X - mu) / sd)


def walk_forward(frame, step=5, min_train=MIN_TRAIN, last=None):
    """Honest backtest: every `step` days refit on days < t, forecast the next `step` days. -> DataFrame of out-of-sample predictions."""
    use = frame[frame.ready & frame.target.notna()].reset_index(drop=True)
    if len(use) < min_train + 20:
        raise ValueError(f"need at least {min_train + 20} usable days for a backtest; have {len(use)}")
    X, y = use[FEATURES].to_numpy(), use.target.to_numpy()
    start = min_train if last is None else max(min_train, len(use) - last)
    rows = []
    for i in range(start, len(use), step):
        mdl = _fit(X[:i], y[:i])
        j = min(i + step, len(use))
        pred = _predict(mdl, X[i:j])
        for k, p in zip(range(i, j), pred):
            rows.append((int(use.day.iloc[k]), float(p), float(y[k]), float(use.vol_ewma.iloc[k])))
    return pd.DataFrame(rows, columns=["day", "pred", "actual", "vol"])


def score(bt):
    """Directional accuracy and error vs the random walk (zero return)."""
    e_m, e_rw = bt.actual - bt.pred, bt.actual
    mae_m, mae_rw = float(np.mean(np.abs(e_m))), float(np.mean(np.abs(e_rw)))
    nz = bt.actual != 0
    return {"n": int(len(bt)), "mae_model": mae_m, "mae_random_walk": mae_rw, "skill": 1 - mae_m / mae_rw if mae_rw > 0 else 0.0,
            "mse_skill": 1 - float(np.mean(e_m ** 2)) / float(np.mean(e_rw ** 2)),
            "directional_accuracy": float(np.mean(np.sign(bt.pred[nz]) == np.sign(bt.actual[nz])))}


def forecast(daily, horizon=1, min_skill=0.02, conf=0.8, price_col="vwap", qty_col="qty"):
    """Forecast of the log return over the next `horizon` days (one-step model, iterated by summing expected returns is NOT done:
    for horizon > 1 the forecast is the one-step prediction scaled by sqrt-time uncertainty and zero further drift)."""
    f = build_frame(daily, price_col, qty_col)
    bt = walk_forward(f, last=240)
    sk = score(bt)
    use_model = sk["skill"] >= min_skill
    z = (bt.actual - (bt.pred if use_model else 0.0)) / bt.vol
    zq = float(np.quantile(np.abs(z), conf))                         # standardised absolute residual quantile
    last = f[f.ready].iloc[-1]
    X = last[FEATURES].to_numpy(float).reshape(1, -1)
    use = f[f.ready & f.target.notna()]
    mdl = _fit(use[FEATURES].to_numpy(), use.target.to_numpy())
    mu = float(_predict(mdl, X)[0]) if use_model else 0.0
    vol = float(last.vol_ewma)
    half = zq * vol * math.sqrt(horizon)
    price = float(math.exp(last.logp))
    regimes = classify_regimes(f.vol_ewma.to_numpy())
    return {"available": True, "method": "ridge" if use_model else "random_walk", "horizon_days": horizon, "current_price": price,
            "expected_return": mu, "expected_price": price * math.exp(mu), "interval_low": price * math.exp(mu - half),
            "interval_high": price * math.exp(mu + half), "interval_nominal": conf, "daily_vol": vol, "regime": int(regimes[-1]),
            "backtest": sk, "backtest_coverage": float(np.mean(np.abs(z) <= zq)),
            "message": None if use_model else "The model did not beat the random walk in backtesting, so no drift is claimed."}


# -------------------------------------------------------------------------------------------- demand elasticity
def _ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def _hc_se(X, y, beta):
    r = y - X @ beta
    bread = np.linalg.inv(X.T @ X)
    meat = X.T @ (X * (r ** 2)[:, None])
    return np.sqrt(np.diag(bread @ meat @ bread) * len(y) / max(1, len(y) - X.shape[1]))


def elasticity(log_q, log_p, controls=None, instrument=None):
    """Price elasticity of demand: coefficient on log price in log quantity ~ log price + controls.
    instrument=None -> OLS. Otherwise 2SLS with the instrument(s) (columns), and the first-stage F statistic for relevance.
    -> dict(method, elasticity, se, first_stage_f). Robust (HC1) standard errors; the 2SLS ones use the structural residuals."""
    lq, lp = np.asarray(log_q, float), np.asarray(log_p, float)
    n = len(lq)
    C = np.ones((n, 1)) if controls is None else np.column_stack([np.ones(n), np.asarray(controls, float).reshape(n, -1)])
    if instrument is None:
        X = np.column_stack([C, lp])
        beta = _ols(X, lq)
        return {"method": "ols", "elasticity": float(beta[-1]), "se": float(_hc_se(X, lq, beta)[-1]), "first_stage_f": None}
    Zi = np.asarray(instrument, float).reshape(n, -1)
    Z = np.column_stack([C, Zi])
    fs = _ols(Z, lp)
    lph = Z @ fs
    rss_full = float(((lp - lph) ** 2).sum())
    rss_restricted = float(((lp - C @ _ols(C, lp)) ** 2).sum())
    q = Zi.shape[1]
    f_stat = ((rss_restricted - rss_full) / q) / (rss_full / (n - Z.shape[1]))
    Xh = np.column_stack([C, lph])
    beta = _ols(Xh, lq)
    X = np.column_stack([C, lp])
    resid = lq - X @ beta                                            # structural residuals use the ACTUAL price
    bread = np.linalg.inv(Xh.T @ Xh)
    meat = Xh.T @ (Xh * (resid ** 2)[:, None])
    se = np.sqrt(np.diag(bread @ meat @ bread) * n / max(1, n - X.shape[1]))
    return {"method": "2sls", "elasticity": float(beta[-1]), "se": float(se[-1]), "first_stage_f": float(f_stat)}


def demand_curve(log_q_at_ref, ref_price, e, prices):
    """Quantity at each price under constant elasticity e (negative): Q(p) = Q_ref * (p / ref)^e."""
    return [float(math.exp(log_q_at_ref) * (p / ref_price) ** e) for p in prices]


# ------------------------------------------------------------------------------------- multi-horizon expectations
def horizon_outlook(frame, horizons=(1, 5, 10, 20, 30), folds=3, fold_len=30, alpha=30.0):
    """Direct multi-horizon models: for each h, ridge on today's features -> cumulative log return over the next h days.
    Validated by `folds` expanding-window refits (each predicts the next `fold_len` origins) so the residual spread and the skill
    versus a random walk are out-of-sample. A horizon whose model does not beat the random walk gets zero drift.
    -> dict(horizons, mean (expected cumulative log return per horizon), sd (out-of-sample residual sd), skill, used_model)."""
    lp = frame.logp.to_numpy()
    X_all = frame[FEATURES].to_numpy()
    ok = frame.ready.to_numpy()
    out = {"horizons": [], "mean": [], "sd": [], "skill": [], "used_model": []}
    for h in horizons:
        n = len(frame)
        idx = np.array([i for i in range(n) if ok[i] and i + h < n])
        if len(idx) < MIN_TRAIN + folds * fold_len // 2:
            continue
        y = np.array([lp[i + h] - lp[i] for i in idx])
        X = X_all[idx]
        errs_m, errs_rw = [], []
        for k in range(folds, 0, -1):
            cut = len(idx) - k * fold_len
            if cut < MIN_TRAIN:
                continue
            train = np.arange(len(idx)) < cut - h                          # no overlap between training targets and the validation origins
            test = (np.arange(len(idx)) >= cut) & (np.arange(len(idx)) < cut + fold_len)
            if train.sum() < MIN_TRAIN or test.sum() == 0:
                continue
            m = _fit(X[train], y[train], alpha)
            errs_m.extend((y[test] - _predict(m, X[test])).tolist())
            errs_rw.extend(y[test].tolist())
        if not errs_m:
            continue
        mse_m, mse_rw = float(np.mean(np.square(errs_m))), float(np.mean(np.square(errs_rw)))
        skill = 1 - mse_m / mse_rw
        use = skill > 0.02
        full = _fit(X, y, alpha)
        newest = np.where(ok)[0][-1]
        mean = float(_predict(full, X_all[newest:newest + 1])[0]) if use else 0.0
        out["horizons"].append(int(h))
        out["mean"].append(mean)
        out["sd"].append(float(np.sqrt(mse_m if use else mse_rw)))
        out["skill"].append(float(skill))
        out["used_model"].append(bool(use))
    if not out["horizons"]:
        raise ValueError("not enough history for multi-horizon forecasts")
    return out
