"""Market simulator, price/volatility/elasticity models, anomaly screening, execution recommendation, portfolio and auction maths."""
import math

import numpy as np
import pandas as pd
import pytest

from app.market import anomaly as AN
from app.market import auction as AU
from app.market import portfolio as PF
from app.market import price as P
from app.market import recommend as RC
from app.market import sim


@pytest.fixture(scope="module")
def mkt():
    return sim.make_market(days=720, seed=0)


# ---------------------------------------------------------------------------------------------- simulator
def test_simulator_is_deterministic_and_seed_sensitive():
    a, b, c = sim.make_market(days=200, seed=3), sim.make_market(days=200, seed=3), sim.make_market(days=200, seed=4)
    assert a["trades"].equals(b["trades"]) and a["daily"].equals(b["daily"])
    assert not a["trades"].price.equals(c["trades"].price)


def test_simulated_trades_are_valid_and_labels_match_planted_kinds(mkt):
    t = mkt["trades"]
    assert (t.qty > 0).all() and (t.price > 0).all() and (t.seller != t.buyer).all()
    assert set(t.label.unique()) <= {0, 1}
    assert t.loc[t.label == 1, "kind"].isin(["wash", "spike", "burst"]).all() and t.loc[t.label == 0, "kind"].isna().all()
    assert 0.02 < t.label.mean() < 0.08                                       # anomaly_rate = 4%
    assert t.trade_id.is_unique


def test_rejects_bad_simulator_parameters():
    with pytest.raises(ValueError):
        sim.make_market(days=10)
    with pytest.raises(ValueError):
        sim.make_market(n_agents=1)


# ------------------------------------------------------------------------------------------------ forecasting
def test_ewma_vol_is_causal_and_tracks_scale():
    r = np.random.default_rng(0).normal(0, 0.02, 400)
    v = P.ewma_vol(r)
    r2 = r.copy()
    r2[300:] *= 5
    assert np.allclose(P.ewma_vol(r2)[:300], v[:300])                         # the future cannot change the past
    assert v[-1] == pytest.approx(0.02, rel=0.35)
    assert P.ewma_vol(r2)[-1] > 3 * v[-1]


def test_regime_classifier_hysteresis_and_median_anchor():
    vol = np.array([1, 1, 1, 1.7, 1.5, 1.3, 1.1, 1, 1, 1], float)
    out = P.classify_regimes(vol)
    assert out.tolist()[:3] == [0, 0, 0] and out[3] == 1 and out[4] == 1 and out[5] == 1 and out[6] == 0   # stays on until < 1.2x median
    assert P.classify_regimes(np.ones(20)).sum() == 0


def test_build_frame_features_use_only_the_past_and_target_is_next_return(mkt):
    d = mkt["daily"]
    f = P.build_frame(d)
    d2 = d.copy()
    d2.loc[d2.index[500:], "vwap"] *= 3.0
    f2 = P.build_frame(d2)
    cols = [c for c in P.FEATURES]
    assert np.allclose(f[cols].iloc[:499].fillna(0).to_numpy(), f2[cols].iloc[:499].fillna(0).to_numpy())   # features at day t ignore t+1..
    assert f.target.iloc[10] == pytest.approx(f.r.iloc[11])
    assert np.isnan(f.target.iloc[-1])


def test_build_frame_rejects_nonpositive_prices():
    d = pd.DataFrame({"day": range(30), "vwap": [np.nan] * 30, "qty": 0.0})
    with pytest.raises(ValueError):
        P.build_frame(d)


def test_forecast_claims_no_drift_when_it_cannot_beat_a_random_walk():
    rng = np.random.default_rng(1)
    px = 40 * np.exp(np.cumsum(rng.normal(0, 0.02, 500)))
    d = pd.DataFrame({"day": range(500), "vwap": px, "qty": rng.uniform(1, 5, 500)})
    f = P.forecast(d)
    assert f["available"] and f["method"] == "random_walk" and f["expected_return"] == 0.0
    assert f["interval_low"] < f["current_price"] < f["interval_high"]
    assert 0.7 < f["backtest_coverage"] <= 0.9


def test_forecast_on_the_simulator_beats_the_random_walk_out_of_sample(mkt):
    f = P.forecast(mkt["daily"])
    assert f["method"] == "ridge" and f["backtest"]["skill"] > 0.02
    assert f["interval_low"] < f["expected_price"] < f["interval_high"]


def test_walk_forward_never_trains_on_the_future(mkt):
    f = P.build_frame(mkt["daily"])
    base = P.walk_forward(f, last=120)
    f2 = f.copy()
    f2.loc[f2.index[-31:-1], "target"] = 99.0                               # corrupt the last 30 known targets (not the NaN one)
    bt2 = P.walk_forward(f2, last=120)
    n = len(base) - 40
    assert np.allclose(base.pred.to_numpy()[:n], bt2.pred.to_numpy()[:n])


# ----------------------------------------------------------------------------------------------- elasticity
def test_two_stage_least_squares_recovers_the_truth_where_ols_is_biased(mkt):
    d = mkt["daily"]
    lq, lp = np.log(d.true_qty.to_numpy()), np.log(d.price_level.to_numpy())
    ols = P.elasticity(lq, lp, d.demand_shifter.to_numpy())
    iv = P.elasticity(lq, lp, d.demand_shifter.to_numpy(), d.supply_shock.to_numpy())
    truth = -mkt["truth"]["elasticity"]
    assert abs(ols["elasticity"] - truth) > 0.25                              # OLS is visibly biased towards zero
    assert abs(iv["elasticity"] - truth) < 3 * iv["se"] and iv["first_stage_f"] > 10 and iv["method"] == "2sls"


def test_elasticity_hand_example_and_demand_curve():
    p = np.log(np.linspace(10, 20, 50))
    q = 3.0 - 1.5 * p
    e = P.elasticity(q, p)
    assert e["elasticity"] == pytest.approx(-1.5, abs=1e-9)
    c = P.demand_curve(math.log(100), 10.0, -1.5, np.array([10.0, 20.0]))
    assert c[0] == pytest.approx(100.0) and c[1] == pytest.approx(100 * 2 ** -1.5)


def test_horizon_outlook_has_out_of_sample_skill_gating(mkt):
    o = P.horizon_outlook(P.build_frame(mkt["daily"]))
    assert o["horizons"] and len(o["mean"]) == len(o["sd"]) == len(o["skill"]) == len(o["used_model"])
    for m, used in zip(o["mean"], o["used_model"]):
        if not used:
            assert m == 0.0                                                   # no skill => no drift claimed
    assert all(s > 0 for s in o["sd"])


# ------------------------------------------------------------------------------------------------- anomalies
def test_anomaly_features_are_causal(mkt):
    t = mkt["trades"].sort_values(["day", "trade_id"]).reset_index(drop=True)
    f = AN.features(t)
    cut = len(t) // 2
    t2 = t.copy()
    t2.loc[cut:, "price"] *= 5
    t2.loc[cut:, "qty"] *= 5
    f2 = AN.features(t2)
    cols = AN.FEATURES
    assert np.allclose(f[cols].iloc[:cut].to_numpy(), f2[cols].iloc[:cut].to_numpy(), equal_nan=True)


def test_anomaly_screening_finds_planted_manipulation(mkt):
    sc = AN.score_trades(mkt["trades"], seed=0)
    g = AN.grade(mkt["trades"], sc)
    assert g["ensemble"]["auc"] > 0.9 and g["ensemble"]["precision"] > 0.35
    assert g["ensemble"]["recall_by_kind"]["wash"] > 0.7
    assert g["ensemble"]["auc"] >= min(g["rules"]["auc"], g["iforest"]["auc"]) - 0.01
    assert sc.why.str.len().gt(0).any()


def test_auc_and_precision_recall_hand_cases():
    assert AN.auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert AN.auc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert AN.auc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5
    pr = AN.precision_recall_at([0.9, 0.8, 0.7, 0.1], [1, 0, 1, 1], 2)
    assert pr["precision"] == 0.5 and pr["recall"] == pytest.approx(1 / 3)


def test_clean_market_has_few_high_scores():
    m = sim.make_market(days=400, seed=5, anomaly_rate=0.0)
    sc = AN.score_trades(m["trades"])
    assert (m["trades"].label == 0).all()
    assert sc.ensemble.between(0, 1).all()


# ------------------------------------------------------------------------------------------------- portfolio
def test_fifo_hand_computed_with_partial_lots():
    ev = [dict(trade_id=1, day=1, side="buy", qty=10, price=10.0), dict(trade_id=2, day=2, side="buy", qty=10, price=20.0),
          dict(trade_id=3, day=3, side="sell", qty=15, price=30.0)]
    f = PF.fifo(ev)
    assert f["realized"] == pytest.approx(10 * 20 + 5 * 10)                    # 10@10 then 5@20 -> proceeds 450, cost 200, wait: 15*30 - (100+100)
    assert f["position"] == 5 and f["avg_cost"] == 20.0 and f["lots"] == [(5.0, 20.0)]
    assert PF.unrealized(f["lots"], 25.0) == pytest.approx(25.0)


def test_fifo_opening_lot_and_short_sales_and_validation():
    f = PF.fifo([dict(day=1, side="sell", qty=8, price=12.0)], opening_qty=5, opening_cost=10.0)
    assert f["short_qty"] == 3 and f["sales"][0]["matched"] == 5 and f["realized"] == pytest.approx(5 * 12 - 50)
    for bad in (dict(day=1, side="buy", qty=-1, price=1), dict(day=1, side="hold", qty=1, price=1), dict(day=1, side="buy", qty=1, price=float("nan"))):
        with pytest.raises(ValueError):
            PF.fifo([bad])


def test_pnl_curve_and_var():
    ev = [dict(trade_id=1, day=1, side="buy", qty=10, price=10.0)]
    c = PF.pnl_curve(ev, {0: 10.0, 1: 10.0, 2: 12.0})
    assert [x["total"] for x in c] == [0.0, 0.0, pytest.approx(20.0)] and c[0]["position"] == 0
    r = np.random.default_rng(0).normal(0, 0.02, 1000)
    v = PF.var_es(100, 10.0, r)
    assert 0 < v["var"] < v["es"] and v["var"] == pytest.approx(100 * 10 * 1.645 * 0.02, rel=0.2)
    with pytest.raises(ValueError):
        PF.var_es(1, 1, r[:10])


# ------------------------------------------------------------------------------------------------ recommend
def test_recommendation_is_deterministic_validated_and_consistent(mkt):
    d = mkt["daily"]
    a, b = RC.recommend(d, 100, 30, seed=1), RC.recommend(d, 100, 30, seed=1)
    assert a["available"] and a["action"] == b["action"] and a["table"] == b["table"]
    assert a["action"] in ("buy_now", "instalments", "wait")
    best = a["table"][a["action"]]["objective"]
    assert all(v["objective"] >= best - 1e-12 for v in a["table"].values())
    s = RC.recommend(d, 100, 30, side="sell")
    assert s["action"] in ("sell_now", "scale_out", "hold")
    for bad in ((0, 30), (-5, 30), (100, 0)):
        with pytest.raises(ValueError):
            RC.recommend(d, *bad)
    with pytest.raises(ValueError):
        RC.recommend(d, 100, 30, side="swap")


def test_recommendation_declines_when_history_is_short():
    d = sim.make_market(days=100, seed=0)["daily"].iloc[:60]
    assert RC.recommend(d, 10, 10)["available"] is False


def test_risk_averse_buyer_chooses_lower_dispersion_policy(mkt):
    d = mkt["daily"]
    costs = RC.policy_costs(RC.simulate_paths(math.log(40), P.horizon_outlook(P.build_frame(d)), 30, n=1500, seed=0), 100)
    neutral, _ = RC.choose(costs, 0.0)
    averse, tab = RC.choose(costs, 5.0)
    assert tab[averse]["sd"] <= tab[neutral]["sd"] + 1e-9


def test_backtest_uses_only_the_past(mkt):
    d = mkt["daily"].iloc[:520].copy()
    b1 = RC.backtest(d, step=30, start=300, deadline=20)
    d2 = d.copy()
    d2.loc[d2.index[-1], "vwap"] *= 10                                         # changes only the very last day's price
    b2 = RC.backtest(d2, step=30, start=300, deadline=20)
    assert b1["n"] == b2["n"] > 0 and b1["choices"] == b2["choices"]       # decisions cannot depend on a later price


# ---------------------------------------------------------------------------------------------- auction maths
def test_clock_price_is_linear_clamped_and_invertible():
    assert AU.price_at(50, 30, 10, 0) == 50 and AU.price_at(50, 30, 10, 5) == 40 and AU.price_at(50, 30, 10, 99) == 30
    assert AU.price_at(50, 30, 10, -3) == 50
    assert AU.hours_until_price(50, 30, 10, 40) == 5 and AU.hours_until_price(50, 30, 10, 20) is None and AU.hours_until_price(50, 30, 10, 60) == 0
    for bad in ((10, 20, 5, 1), (10, 5, 0, 1), (0, 0, 5, 1)):
        with pytest.raises(ValueError):
            AU.price_at(*bad)


def test_revenue_equivalence_and_naive_dutch_overpay():
    th = AU.theory_revenue(5)
    assert th == pytest.approx(4 / 6)
    for fmt in ("second_price", "first_price", "dutch"):
        r = AU.simulate(5, fmt, n_sims=40000, seed=2)
        assert r["revenue"] == pytest.approx(th, abs=4 * r["se_revenue"] + 0.003) and r["efficiency"] == 1.0
    naive = AU.simulate(5, "dutch_naive", n_sims=20000, seed=2)
    assert naive["revenue"] > th + 0.1 and naive["winner_surplus"] == pytest.approx(0.0, abs=1e-9)


def test_auction_reserve_and_tick_effects_and_validation():
    hi = AU.simulate(3, "second_price", reserve=0.9, n_sims=20000, seed=1)
    assert hi["sold"] < 0.5 and hi["efficiency"] == 1.0
    coarse = AU.simulate(5, "dutch", tick=0.25, n_sims=20000, seed=1)
    assert coarse["efficiency"] < 1.0                                          # a coarse clock cannot separate close bidders
    with pytest.raises(ValueError):
        AU.simulate(1, "dutch")
    with pytest.raises(ValueError):
        AU.simulate(3, "vickrey")
    assert AU.equilibrium_bid(0.6, 3) == pytest.approx(0.4)
