"""Monitoring: "is this plant emitting what its operating conditions say it should?"

For every month from `first_origin` on, the expected emissions come from a model trained ONLY on earlier months (rolling origin,
refit every `step` months). That ordering matters: a model that has already seen a plant's recent drift will have absorbed it
and report nothing wrong. Each expected value carries a conformal interval measured on out-of-time errors.

A single month outside its interval is noise (an 80% interval is exceeded one month in five). The plant-level signal is the
AVERAGE excess over the last `window` months. It must be (1) material (>= min_excess), (2) statistically clear (>= z_min standard
errors of that average) and (3) persistent: at least two thirds of those months individually above half the threshold, so one
wild month cannot trigger it. A flag is a lead to investigate, never proof of a fault.

Anomaly-aware retraining (`quarantine=True`): once a plant is flagged, its flagged months are kept out of later training sets so
the model cannot learn the fault as the new normal.
"""
import numpy as np
import pandas as pd

from . import uncertainty as U

MIN_EXCESS = 0.08
Z_MIN = 3.0
WINDOW = 3


def robust_sigma(resid):
    """Noise level of the log residuals, resistant to the very anomalies we are looking for (MAD)."""
    r = np.asarray(resid, dtype=float)
    return float(1.4826 * np.median(np.abs(r - np.median(r)))) or 1e-6


def rolling_expected(panel, make_model, alpha=0.2, first_origin=24, step=6, calib_months=6, quarantine=True,
                     min_excess=MIN_EXCESS, z_min=Z_MIN, window=WINDOW):
    """Returns the panel's rows from `first_origin` on, with expected/lo/hi (kg), excess, and the rolling plant-level flag."""
    scored, banned = [], {}                                         # banned: est_id -> first month excluded from training
    tmax = int(panel.t.max())
    for origin in range(first_origin, tmax + 1, step):
        history = panel[panel.t < origin]
        for est, start in banned.items():
            history = history[~((history.est_id == est) & (history.t >= start))]
        train, calib = U.split_by_time(history, calib_months)
        sc = U.SplitConformal(make_model(), alpha=alpha).fit(train, calib)
        window_rows = panel[(panel.t >= origin) & (panel.t < origin + step)].copy()
        lo, hi, mid = sc.predict_interval(window_rows)
        window_rows["pred"], window_rows["lo"], window_rows["hi"], window_rows["origin"] = mid, lo, hi, origin
        scored.append(window_rows)
        if quarantine:
            flagged = flag_plants(pd.concat(scored), calib, sc, min_excess, z_min, window)
            for est, first in flagged.items():
                banned.setdefault(est, first)
    out = pd.concat(scored).sort_values(["est_id", "t"]).reset_index(drop=True)
    return annotate(out, min_excess, z_min, window)


def flag_plants(scored, calib, sc, min_excess, z_min, window):
    """est_id -> first month whose rolling-window flag fired (used to quarantine data for later retraining)."""
    sigma = robust_sigma(calib["y"].values - sc.model.predict(calib))
    ann = annotate(scored.assign(sigma=sigma), min_excess, z_min, window)
    first = ann[ann.flag].groupby("est_id").t.min() - (window - 1)
    return first.to_dict()


def annotate(df, min_excess=MIN_EXCESS, z_min=Z_MIN, window=WINDOW):
    df = df.copy()
    df["resid"] = df["y"] - df["pred"]
    sigma = df["sigma"] if "sigma" in df else pd.Series(robust_sigma(df["resid"]), index=df.index)
    df["sigma"] = sigma
    df["expected_kg"], df["lo_kg"], df["hi_kg"] = np.exp(df.pred), np.exp(df.lo), np.exp(df.hi)
    df["excess"] = df["regulated_kg"] / df["expected_kg"] - 1
    df["outside"] = (df.y > df.hi) | (df.y < df.lo)
    df = df.sort_values(["est_id", "t"])
    g = df.groupby("est_id")
    mean_resid = g["resid"].transform(lambda s: s.rolling(window, min_periods=window).mean())
    df["excess_roll"] = np.expm1(mean_resid)
    df["z_roll"] = mean_resid / (df["sigma"] / np.sqrt(window))
    elevated = (df["resid"] >= np.log1p(min_excess / 2)).astype(float)
    df["n_elevated"] = elevated.groupby(df["est_id"]).transform(lambda s: s.rolling(window, min_periods=window).sum())
    df["flag"] = (df.excess_roll >= min_excess) & (df.z_roll >= z_min) & (df.n_elevated >= int(np.ceil(window * 2 / 3)))
    return df.reindex(df.index)
