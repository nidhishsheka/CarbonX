"""Model zoo. Every model has the same two methods on the PANEL DataFrame:  fit(train_df) and predict(df) -> log(regulated kg).

Learners (use operating-condition features only, see dataset.py):
    linear         ordinary least squares on log emissions: the baseline everything else must beat
    random_forest  non-linear, averages many decorrelated trees
    xgboost / lightgbm / catboost   gradient-boosted trees, three different tree-growing strategies

Reference points (not trained on the operating-condition features):
    persistence    each plant's last observed intensity x this month's production   (the natural "naive" forecast)
    sector_median  the sector's median intensity x production                         (what a plant with no history gets)
    physics        the digital twin's forward model with the plant's true parameters  (a ceiling: needs no learning)
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..twin.accounting import Drivers, Effects, Plant, expected_emissions
from . import dataset as D

LEARNERS = ["linear", "random_forest", "xgboost", "lightgbm", "catboost"]
REFERENCES = ["persistence", "sector_median", "physics"]


def _log_intensity(df):
    return df["y"].values - np.log(np.maximum(df["production_t"].values, 1e-6))


class FeatureModel:
    def __init__(self, name, make_estimator, feature_set="drivers"):
        self.name, self.feature_set, self._make = name, feature_set, make_estimator
        self.est = None

    def fit(self, df):
        self.est = self._make()
        self.est.fit(D.features(df, self.feature_set).values, df["y"].values)
        return self

    def predict(self, df):
        return np.asarray(self.est.predict(D.features(df, self.feature_set).values), dtype=float)


class Persistence:
    name = "persistence"

    def fit(self, df):
        last = df.sort_values("t").groupby("est_id").tail(1)
        self.last = dict(zip(last.est_id, _log_intensity(last)))
        sector = df.assign(li=_log_intensity(df)).groupby("sector").li.median()
        self.sector = sector.to_dict()
        self.fallback = float(np.median(_log_intensity(df)))
        return self

    def predict(self, df):
        li = [self.last.get(e, self.sector.get(s, self.fallback)) for e, s in zip(df.est_id, df.sector)]
        return np.log(np.maximum(df["production_t"].values, 1e-6)) + np.asarray(li)


class SectorMedian:
    name = "sector_median"

    def fit(self, df):
        self.sector = df.assign(li=_log_intensity(df)).groupby("sector").li.median().to_dict()
        self.fallback = float(np.median(_log_intensity(df)))
        return self

    def predict(self, df):
        return np.log(np.maximum(df["production_t"].values, 1e-6)) + np.asarray([self.sector.get(s, self.fallback) for s in df.sector])


class PhysicsOracle:
    """The twin's forward model with each plant's true parameters. It is handed no training data; it shows the ceiling."""
    name = "physics"

    def fit(self, df):
        return self

    def predict(self, df):
        out = []
        for r in df.itertuples():
            temp = 25.0 if np.isnan(r.avg_temp_c) else r.avg_temp_c
            plant = Plant(sector=r.sector, fuel_type=r.fuel_type, grid_factor=r.grid_factor, capacity_t=r.capacity_t,
                          age_years=r.age_years, mgmt_score=r.mgmt_score, automation=r.automation)
            b = expected_emissions(Drivers(r.production_t, r.operating_hours_raw, temp), plant, Effects(renewable_share=r.renewable_share))
            out.append(np.log(max(b.regulated, 1.0)))
        return np.asarray(out)


class PhysicsPrior(PhysicsOracle):
    """The twin's forward model as a PRIOR, optionally mis-specified, as a real twin built from generic sector defaults would be.

    bias_sd        each sector's emissions are off by a fixed random factor, log-normal with this sd (0.1 = about +-10%)
    age_slope_err  the twin gets the ageing penalty wrong: adds this x (age - 10 years) to log emissions
    util_err       the twin under/over-states the partial-load penalty: adds this x (1 - utilisation)^2   (NON-linear)
    temp_err       the twin mis-states the cooling load: adds this x max(0, temp - 26 C) / 10             (a hinge, NON-linear)
    With all at 0 it IS the oracle; the experiments raise them to test how much a wrong prior still helps. The first two
    errors are linear in the features, so a linear residual model can undo them exactly; the last two it cannot."""
    name = "physics_prior"

    def __init__(self, bias_sd=0.0, age_slope_err=0.0, util_err=0.0, temp_err=0.0, seed=0):
        self.bias_sd, self.age_slope_err, self.util_err, self.temp_err = bias_sd, age_slope_err, util_err, temp_err
        rng = np.random.default_rng(seed)
        self.sector_bias = {k: float(rng.normal(0, bias_sd)) if bias_sd else 0.0 for k in D.SECTOR_KEYS}

    def predict(self, df):
        base = super().predict(df)
        bias = np.asarray([self.sector_bias[s] for s in df.sector])
        temp = np.nan_to_num(df["avg_temp_c"].values, nan=26.0)
        return (base + bias + self.age_slope_err * (df["age_years"].values - 10.0)
                + self.util_err * (1 - np.minimum(df["utilization"].values, 1.0)) ** 2
                + self.temp_err * np.maximum(0.0, temp - 26.0) / 10.0)


class HybridModel:
    """prediction = physics prior + learner(residual).  The learner sees the operating conditions AND the prior's own
    prediction, and is trained on  log(actual) - prior.  A good prior leaves it only noise to learn; a wrong one leaves
    it a smooth, learnable correction. Either way it cannot drift far from physics, which is what unseen plants need."""

    def __init__(self, name, make_estimator, prior, feature_set="drivers"):
        self.name, self.feature_set, self._make, self.prior = name, feature_set, make_estimator, prior

    def _x(self, df, prior_log):
        return np.column_stack([D.features(df, self.feature_set).values, prior_log])

    def fit(self, df):
        prior_log = self.prior.predict(df)
        self.est = self._make()
        self.est.fit(self._x(df, prior_log), df["y"].values - prior_log)
        return self

    def predict(self, df):
        prior_log = self.prior.predict(df)
        return prior_log + np.asarray(self.est.predict(self._x(df, prior_log)), dtype=float)


def _estimator(name, fast, seed):
    n = (60 if fast else None)
    if name == "linear":
        return lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression())
    if name == "random_forest":
        return lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(
            n_estimators=n or 300, min_samples_leaf=3, max_features=0.6, n_jobs=1, random_state=seed))
    if name == "xgboost":
        import xgboost as xgb
        return lambda: xgb.XGBRegressor(n_estimators=n or 500, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8,
                                        reg_lambda=2.0, tree_method="hist", n_jobs=1, random_state=seed)
    if name == "lightgbm":
        import lightgbm as lgb
        return lambda: lgb.LGBMRegressor(n_estimators=n or 500, learning_rate=0.05, num_leaves=31, min_child_samples=20, subsample=0.8,
                                         subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0, n_jobs=1, random_state=seed, verbose=-1)
    if name == "catboost":
        import catboost as cb
        return lambda: cb.CatBoostRegressor(iterations=n or 500, learning_rate=0.06, depth=6, thread_count=1, random_seed=seed, verbose=0)
    raise KeyError(name)


def available_learners():
    out = []
    for name in LEARNERS:
        try:
            _estimator(name, True, 0)
            out.append(name)
        except ImportError:
            pass
    return out


def make_models(names=None, fast=False, seed=0, feature_set="drivers", prior=None):
    """name -> unfitted model. `names=None` means every learner whose library is installed plus the three reference points.
    A name like 'hybrid_lightgbm' is that learner on top of `prior` (a PhysicsPrior; default: the exact physics)."""
    wanted = names or (available_learners() + REFERENCES)
    out = {}
    for name in wanted:
        if name == "physics_prior":
            out[name] = prior or PhysicsPrior()
            continue
        if name.startswith("hybrid_"):
            out[name] = HybridModel(name, _estimator(name[len("hybrid_"):], fast, seed), prior or PhysicsPrior(), feature_set)
            continue
        if name == "persistence":
            out[name] = Persistence()
        elif name == "sector_median":
            out[name] = SectorMedian()
        elif name == "physics":
            out[name] = PhysicsOracle()
        else:
            out[name] = FeatureModel(name, _estimator(name, fast, seed), feature_set)
    return out
