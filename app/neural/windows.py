"""Turning the plant-month panel into supervised sequences: the last W months -> next month's change in log emissions.

Design choices that matter for honesty:
  * The target is the CHANGE in log regulated emissions from the last observed month (a plant's level is huge and uninteresting;
    the forecast task is the movement). Persistence ("no change") is therefore the zero forecast.
  * Window features describe the PAST only (months s-W+1..s). Covariates for the month being forecast (s+1) are limited to what a
    planner knows in advance: the calendar, planned utilisation, the maintenance flag (a scheduled event; in the simulator it is a fixed
    month per plant) and the plant's fixed traits. Actual
    next-month production, temperature and renewable share are NOT used, because they would not be known when forecasting.
  * Scalers are fitted on training windows only and applied unchanged to later data.
"""
import numpy as np
import pandas as pd

from ..intelligence import dataset as D

WINDOW = 12
STEP_FEATURES = ["y_rel", "log_production", "utilization", "avg_temp_c", "maintenance_flag", "renewable_share", "month_sin", "month_cos"]
KNOWN_FEATURES = ["planned_utilization", "maintenance_flag", "month_sin", "month_cos", "log_capacity", "age_years", "automation",
                  "mgmt_score", "grid_factor"] + [f"sector_{k}" for k in D.SECTOR_KEYS]


class Windows:
    """Arrays for every (plant, origin month): X (N,W,F), K (N,Kn), y (N,1) = delta log emissions, plus metadata."""
    def __init__(self, X, K, y, est_id, target_t, last_y, target_period):
        self.X, self.K, self.y = X, K, y
        self.est_id, self.target_t, self.last_y, self.target_period = est_id, target_t, last_y, target_period

    def __len__(self):
        return len(self.y)

    def take(self, mask):
        m = np.asarray(mask, dtype=bool)
        return Windows(self.X[m], self.K[m], self.y[m], self.est_id[m], self.target_t[m], self.last_y[m], self.target_period[m])

    def levels(self, delta):
        """Forecast delta -> forecast log emissions level."""
        return self.last_y + np.asarray(delta).reshape(-1)


def make_windows(panel, window=WINDOW):
    if panel.empty:
        raise ValueError("no plant-month data")
    df = panel.sort_values(["est_id", "t"]).copy()
    df["planned_utilization"] = df["planned_utilization"].fillna(df["utilization"])
    df["avg_temp_c"] = df["avg_temp_c"].fillna(df["avg_temp_c"].mean())
    Xs, Ks, ys, ids, tt, ly, per = [], [], [], [], [], [], []
    for est, g in df.groupby("est_id", sort=True):
        g = g.reset_index(drop=True)
        if len(g) < window + 1 or (np.diff(g.t.to_numpy()) != 1).any():
            continue                                                         # gaps would silently shift "next month"
        y = g["y"].to_numpy()
        base = g[["log_production", "utilization", "avg_temp_c", "maintenance_flag", "renewable_share", "month_sin", "month_cos"]].to_numpy(float)
        kn = g[KNOWN_FEATURES].to_numpy(float)
        for s in range(window - 1, len(g) - 1):
            w = slice(s - window + 1, s + 1)
            rel = (y[w] - y[s])[:, None]
            Xs.append(np.hstack([rel, base[w]]))
            Ks.append(kn[s + 1])
            ys.append(y[s + 1] - y[s])
            ids.append(est)
            tt.append(int(g.t.iloc[s + 1]))
            ly.append(y[s])
            per.append(g.period.iloc[s + 1])
    if not Xs:
        raise ValueError(f"no plant has {window + 1} consecutive months")
    return Windows(np.array(Xs), np.array(Ks), np.array(ys).reshape(-1, 1), np.array(ids), np.array(tt), np.array(ly), np.array(per))


class Scaler:
    """Per-feature standardisation fitted on training data only."""
    def fit(self, X, K, y):
        self.xm, self.xs = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0)
        self.km, self.ks = K.mean(0), K.std(0)
        self.ym, self.ys = float(y.mean()), float(y.std())
        for name in ("xs", "ks"):
            a = getattr(self, name)
            a[a < 1e-9] = 1.0
        if self.ys < 1e-9:
            self.ys = 1.0
        return self

    def x(self, X):
        return (X - self.xm) / self.xs

    def k(self, K):
        return (K - self.km) / self.ks

    def y(self, y):
        return (y - self.ym) / self.ys

    def y_inv(self, z):
        return z * self.ys + self.ym

    def width_inv(self, z):
        return z * self.ys
