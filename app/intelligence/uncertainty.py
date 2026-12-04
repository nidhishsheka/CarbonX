"""Prediction intervals. A point estimate ("expected 1,250 t") is only useful with an honest range around it.

  SplitConformal     wraps ANY point model. Fit on the training months, measure its errors on a later calibration slice, and
                     widen by the empirical error quantile. Distribution-free; guarantees coverage if calibration and test are
                     exchangeable (approximately true for months close in time, which is why the slice is the MOST RECENT one).
  QuantileInterval   quantile regression (linear or gradient-boosted) for the lower/upper quantiles, optionally on top of a
                     physics prior, then conformalised quantile regression (CQR) so the nominal coverage is actually earned.
                     Its width adapts to the row (a noisier month gets a wider range); SplitConformal's does not.

Everything is in log space: an interval [lo, hi] on log-emissions is a multiplicative range on emissions.
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import dataset as D


def conformal_quantile(scores, alpha):
    """The ceil((n+1)(1-alpha))-th smallest score: the finite-sample-correct conformal quantile."""
    scores = np.sort(np.asarray(scores, dtype=float))
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(scores[min(k, n) - 1]) if n else 0.0


def split_by_time(df, calib_months):
    """Fit on everything but the most recent `calib_months` months; calibrate on those."""
    cut = df.t.max() - calib_months + 1
    return df[df.t < cut], df[df.t >= cut]


class SplitConformal:
    def __init__(self, point_model, alpha=0.2, refit=True):
        self.model, self.alpha, self.refit, self.q = point_model, alpha, refit, 0.0

    def fit(self, train, calib):
        self.model.fit(train)
        self.q = conformal_quantile(np.abs(calib["y"].values - self.model.predict(calib)), self.alpha)
        if self.refit:                       # keep the width measured out-of-time, but use the newest months for the point estimate
            self.model.fit(pd.concat([train, calib]))
        return self

    def predict_interval(self, df):
        mid = self.model.predict(df)
        return mid - self.q, mid + self.q, mid


class QuantileInterval:
    def __init__(self, kind="gbm", alpha=0.2, prior=None, conformal=True, feature_set="drivers", seed=0, n_estimators=300):
        self.kind, self.alpha, self.prior, self.conformal = kind, alpha, prior, conformal
        self.feature_set, self.seed, self.n_estimators, self.q = feature_set, seed, n_estimators, 0.0

    def _x(self, df, prior_log):
        x = D.features(df, self.feature_set).values
        return x if prior_log is None else np.column_stack([x, prior_log])

    def _one(self, quantile):
        if self.kind == "linear":
            return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                 QuantileRegressor(quantile=quantile, alpha=0.0, solver="highs"))
        import lightgbm as lgb
        return lgb.LGBMRegressor(objective="quantile", alpha=quantile, n_estimators=self.n_estimators, learning_rate=0.05,
                                 num_leaves=15, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                 n_jobs=1, random_state=self.seed, verbose=-1)

    def _raw(self, df):
        prior = None if self.prior is None else self.prior.predict(df)
        x = self._x(df, prior)
        off = 0.0 if prior is None else prior
        lo, hi, mid = (m.predict(x) + off for m in (self.lo, self.hi, self.mid))
        return np.minimum(lo, hi), np.maximum(lo, hi), mid

    def fit(self, train, calib=None):
        prior = None if self.prior is None else self.prior.predict(train)
        x, target = self._x(train, prior), train["y"].values - (0.0 if prior is None else prior)
        self.lo, self.hi, self.mid = (self._one(q).fit(x, target) for q in (self.alpha / 2, 1 - self.alpha / 2, 0.5))
        if self.conformal and calib is not None and len(calib):
            lo, hi, _ = self._raw(calib)
            y = calib["y"].values
            self.q = conformal_quantile(np.maximum(lo - y, y - hi), self.alpha)       # CQR score; negative when comfortably inside
        return self

    def predict_interval(self, df):
        lo, hi, mid = self._raw(df)
        return lo - self.q, hi + self.q, mid


def interval_metrics(df, lo, hi):
    """coverage = share of months whose actual emissions fall inside the interval; width = mean relative width of the range."""
    y = df["y"].values
    return {"coverage": float(np.mean((y >= lo) & (y <= hi))), "width_pct": float(np.mean(np.exp(hi) / np.exp(lo) - 1)),
            "above": float(np.mean(y > hi)), "below": float(np.mean(y < lo))}
