"""Regression and mutation-killing tests for the market models: causality, hysteresis, standard errors, horizon scaling, ties."""
import math

import numpy as np
import pandas as pd
import pytest

from app.market import anomaly as AN
from app.market import auction as AU
from app.market import price as P
from app.market import recommend as RC
from app.market import sim


@pytest.fixture(scope="module")
def mkt():
    return sim.make_market(days=720, seed=0)


def test_regime_needs_the_enter_threshold_to_turn_on_and_the_leave_threshold_to_turn_off():
    vol = np.array([1.0] * 10 + [1.4, 1.4, 1.4], float)                        # median 1: 1.4 is between leave (1.2) and enter (1.6)
    assert P.classify_regimes(vol).sum() == 0
    up = np.array([1.0] * 10 + [1.7, 1.4, 1.4, 1.1, 1.0], float)
    assert P.classify_regimes(up).tolist()[10:] == [1, 1, 1, 0, 0]


def test_frame_features_at_day_t_ignore_every_later_price(mkt):
    d = mkt["daily"]
    f = P.build_frame(d)
    d2 = d.copy()
    d2.loc[d2.index[500:], "vwap"] *= 3.0
    f2 = P.build_frame(d2)
    assert np.allclose(f[P.FEATURES].iloc[:500].fillna(0).to_numpy(), f2[P.FEATURES].iloc[:500].fillna(0).to_numpy())


def test_walk_forward_block_never_trains_on_its_own_targets(mkt):
    f = P.build_frame(mkt["daily"])
    use = f[f.ready & f.target.notna()]
    base = P.walk_forward(f, last=120)
    start = max(P.MIN_TRAIN, len(use) - 120)
    k = start + 50
    f2 = f.copy()
    f2.loc[use.index[k], "target"] = 99.0
    bt2 = P.walk_forward(f2, last=120)
    n = 55                                                                      # predictions for use-rows start..start+54: the block holding k is included
    assert np.allclose(base.pred.to_numpy()[:n], bt2.pred.to_numpy()[:n])
    assert not np.allclose(base.pred.to_numpy()[n:], bt2.pred.to_numpy()[n:])   # later blocks legitimately learn from it


def test_forecast_interval_widens_with_the_square_root_of_the_horizon(mkt):
    a, b = P.forecast(mkt["daily"], horizon=1), P.forecast(mkt["daily"], horizon=4)
    wa = math.log(a["interval_high"] / a["interval_low"])
    wb = math.log(b["interval_high"] / b["interval_low"])
    assert wb == pytest.approx(2 * wa, rel=1e-6)


def _manual_2sls(lq, lp, Z_extra, ctrl):
    n = len(lq)
    C = np.column_stack([np.ones(n), ctrl])
    Z = np.column_stack([C, Z_extra])
    lph = Z @ np.linalg.lstsq(Z, lp, rcond=None)[0]
    Xh = np.column_stack([C, lph])
    beta = np.linalg.lstsq(Xh, lq, rcond=None)[0]
    resid = lq - np.column_stack([C, lp]) @ beta                                # structural residuals: ACTUAL price
    bread = np.linalg.inv(Xh.T @ Xh)
    meat = Xh.T @ (Xh * (resid ** 2)[:, None])
    V = bread @ meat @ bread * n / (n - Xh.shape[1])                           # HC1
    return beta[-1], math.sqrt(V[-1, -1])


def test_2sls_matches_an_independent_implementation_including_standard_errors():
    rng = np.random.default_rng(4)
    n = 300
    z, c, u = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    lp = 1.0 + 0.8 * z + 0.3 * c + 0.6 * u + rng.normal(size=n) * 0.3
    lq = 2.0 - 1.1 * lp + 0.5 * c + u
    e = P.elasticity(lq, lp, c, z)
    b, se = _manual_2sls(lq, lp, z, c)
    assert e["elasticity"] == pytest.approx(b) and e["se"] == pytest.approx(se)
    ols = P.elasticity(lq, lp, c)
    X = np.column_stack([np.ones(n), c, lp])
    beta = np.linalg.lstsq(X, lq, rcond=None)[0]
    r = lq - X @ beta
    V = np.linalg.inv(X.T @ X) @ (X.T @ (X * (r ** 2)[:, None])) @ np.linalg.inv(X.T @ X) * n / (n - 3)
    assert ols["elasticity"] == pytest.approx(beta[-1]) and ols["se"] == pytest.approx(math.sqrt(V[-1, -1]))


def _random_walk_frame(n=600, seed=0):
    rng = np.random.default_rng(seed)
    px = 40 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    return P.build_frame(pd.DataFrame({"day": range(n), "vwap": px, "qty": rng.uniform(1, 5, n)})), px


def test_horizon_outlook_claims_no_drift_on_a_random_walk_and_uses_the_random_walk_spread():
    f, px = _random_walk_frame()
    o = P.horizon_outlook(f, horizons=(5, 10))
    assert o["horizons"] == [5, 10]
    assert not any(o["used_model"]) and o["mean"] == [0.0, 0.0]
    for h, sd in zip(o["horizons"], o["sd"]):
        assert sd == pytest.approx(0.02 * math.sqrt(h), rel=0.25)


def test_horizon_outlook_training_targets_end_before_each_validation_origin(monkeypatch):
    f, _ = _random_walk_frame()
    calls = []
    orig = P._fit
    monkeypatch.setattr(P, "_fit", lambda X, y, alpha=30.0: (calls.append(len(X)), orig(X, y, alpha))[1])
    h = 5
    P.horizon_outlook(f, horizons=(h,), folds=3, fold_len=30)
    n_idx = int((f.ready.to_numpy() & (np.arange(len(f)) + h < len(f))).sum())
    assert calls[:3] == [n_idx - 90 - h, n_idx - 60 - h, n_idx - 30 - h]


# ---------------------------------------------------------------------------------------------- anomalies
def test_price_deviation_uses_only_the_previous_window_and_excludes_the_trade_itself():
    n = 40
    prices = np.array([10.0, 11.0] * 20)
    prices[30] = 20.0
    t = pd.DataFrame({"trade_id": range(n), "day": range(n), "seller": 1, "buyer": 2, "qty": 5.0, "price": prices})
    f = AN.features(t)
    lp = np.log(prices)
    win = lp[30 - AN.PRIOR:30]
    med = np.median(win)
    mad = 1.4826 * np.median(np.abs(win - med))
    assert f.price_dev[30] == pytest.approx(abs(lp[30] - med) / max(mad, 0.01))
    t2 = t.copy()
    t2.loc[2, "price"] = 400.0                                                  # far outside every later window
    f2 = AN.features(t2)
    assert np.array_equal(f.price_dev.to_numpy()[30:], f2.price_dev.to_numpy()[30:])


# ---------------------------------------------------------------------------------------------- auctions
def test_second_price_with_a_reserve_never_pays_less_than_the_reserve():
    r = AU.simulate(2, "second_price", reserve=0.5, n_sims=60000, seed=0)
    assert r["sold"] == pytest.approx(0.75, abs=0.01)
    assert r["revenue"] == pytest.approx(0.5 * 0.5 + 0.25 * (2 / 3), abs=0.01)  # one bid above reserve pays the reserve; two pay the lower bid


# ------------------------------------------------------------------------------------------- recommendation
def test_simulated_paths_never_shrink_their_spread():
    out = {"horizons": [5, 10, 20], "mean": [0.0, 0.0, 0.0], "sd": [0.1, 0.05, 0.2]}
    p = RC.simulate_paths(0.0, out, 20, n=40000, seed=1)
    assert p[:, 20].std() == pytest.approx(0.2, rel=0.03)
    assert p[:, 10].std() == pytest.approx(0.1, rel=0.04)                       # the dip in the spread curve is flattened, not reversed


def test_risk_aversion_changes_the_choice_between_a_certain_and_a_gambling_policy():
    rng = np.random.default_rng(0)
    steady = np.full(5000, 10.0)
    gamble = 9.0 + np.where(rng.uniform(size=5000) < 0.10, 8.0, 0.0)           # cheaper on average, heavy bad tail
    costs = {"buy_now": steady, "instalments": gamble, "wait": gamble + 1}
    assert RC.choose(costs, 0.0)[0] == "instalments" and RC.choose(costs, 3.0)[0] == "buy_now"
    proceeds = {"buy_now": steady, "instalments": 11.0 - np.where(rng.uniform(size=5000) < 0.10, 8.0, 0.0), "wait": steady - 1}
    assert RC.choose(proceeds, 0.0, side="sell")[0] == "instalments" and RC.choose(proceeds, 3.0, side="sell")[0] == "buy_now"


def test_backtest_decisions_use_only_prices_up_to_the_decision_date(mkt):
    d = mkt["daily"].iloc[:520].reset_index(drop=True)
    b = RC.backtest(d, step=30, start=300, deadline=20)
    first = b["decisions"][0]
    rng = np.random.default_rng(0)
    d2 = d.copy()
    d2.loc[first["t0"] + 1:, "vwap"] = d2.vwap[first["t0"] + 1:].to_numpy() * rng.uniform(0.3, 3.0, len(d2) - first["t0"] - 1)
    b2 = RC.backtest(d2, step=30, start=300, deadline=20)
    assert b2["decisions"][0] == first
    assert first["price0"] == pytest.approx(float(d.vwap.ffill()[first["t0"]]))   # the price the decision started from is that day's price
    assert RC.recommend(d.iloc[:first["t0"] + 1], 100, 20, "buy", 0.25, 0)["action"] == first["choice"]
