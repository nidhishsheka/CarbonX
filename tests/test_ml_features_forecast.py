import numpy as np
import pandas as pd
import pytest

from app.ml import forecast as F
from app.ml.features import PRICE_FEATURES, WARMUP_DAYS, build_price_frame


def make_history(prices, seed=0, start="2026-01-01", dates=None):
    n = len(prices)
    rnd = np.random.default_rng(seed)
    if dates is None:
        dates = pd.date_range(start, periods=n, freq="D").strftime("%Y-%m-%d")
    return pd.DataFrame({
        "trade_date": list(dates), "avg_price": list(prices),
        "credits_traded": rnd.uniform(1, 5, n), "active_listings": rnd.integers(1, 6, n),
        "credits_available": rnd.uniform(1, 20, n)})


def ar_prices(n, phi, sigma=5.0, seed=1):
    rnd = np.random.default_rng(seed)
    p = [100.0]
    for _ in range(n - 1):
        p.append(100 + phi * (p[-1] - 100) + rnd.normal(0, sigma))
    return p


# ------------------------------------------------------------------ features
def test_newest_day_is_the_prediction_row():
    """Regression: the old code dropna()'d the newest row, so 'latest' was really the day before."""
    h = make_history(ar_prices(30, 0.3))
    f = build_price_frame(h)
    last = f.iloc[-1]
    assert last["trade_date"] == h["trade_date"].max()
    assert bool(last["ready"]) and pd.isna(last["target_price"]) and pd.isna(last["target_ret"])
    assert f["ready"].sum() == len(h) - WARMUP_DAYS


def test_features_never_look_ahead():
    base = ar_prices(40, 0.3)
    k = 25
    altered = base[:k + 1] + [p * 3 + 50 for p in base[k + 1:]]          # rewrite the future
    a = build_price_frame(make_history(base))
    b = build_price_frame(make_history(altered))
    cols = ["price"] + PRICE_FEATURES
    pd.testing.assert_frame_equal(a.loc[:k, cols], b.loc[:k, cols])


@pytest.mark.parametrize("k", [10, 17, 29])
def test_training_and_prediction_features_are_identical(k):
    """Features for day k are the same whether computed live (day k is newest) or from a longer history."""
    h = make_history(ar_prices(40, 0.3))
    full = build_price_frame(h).loc[k, PRICE_FEATURES].astype(float)
    live = build_price_frame(h.iloc[: k + 1]).iloc[-1][PRICE_FEATURES].astype(float)
    pd.testing.assert_series_equal(full, live, check_names=False)


def test_zero_or_negative_prices_never_produce_inf():
    prices = ar_prices(30, 0.3)
    prices[12] = 0.0
    prices[13] = -4.0
    f = build_price_frame(make_history(prices))
    assert not np.isinf(f[PRICE_FEATURES].to_numpy(dtype=float)).any()
    assert not f.loc[12:13, "ready"].any()


def test_missing_columns_rejected():
    with pytest.raises(ValueError, match="missing"):
        build_price_frame(pd.DataFrame({"trade_date": ["2026-01-01"], "avg_price": [1.0]}))


# ------------------------------------------------------------------ price forecast
def test_too_little_history_gives_no_forecast():
    r = F.forecast_price(make_history(ar_prices(F.MIN_DAYS - 1, 0.3)))
    assert r["available"] is False and str(F.MIN_DAYS) in r["message"]
    assert F.forecast_price(make_history(ar_prices(F.MIN_DAYS, 0.3)))["available"] is True


def test_empty_history_is_handled():
    r = F.forecast_price(make_history([]))
    assert r["available"] is False


def test_current_price_is_the_latest_days_price():
    prices = ar_prices(40, 0.3)
    prices[-1] = 123.45
    r = F.forecast_price(make_history(prices))
    assert r["current_price"] == 123.45 and r["as_of"] == "2026-02-09"


@pytest.mark.parametrize("seed", range(1, 6))
def test_model_is_used_when_there_is_real_structure(seed):
    """Prices are noise around a fixed level, so the best forecast is that level, not yesterday's price."""
    r = F.forecast_price(make_history(ar_prices(120, 0.0, seed=seed), seed=seed))
    assert r["method"] == "ridge"
    assert r["skill"] >= 0.1 and r["mae"] < r["baseline_mae"]
    assert abs(r["predicted_price"] - 100) < abs(r["current_price"] - 100) or abs(r["current_price"] - 100) < 3


@pytest.mark.parametrize("seed", range(1, 9))
def test_guard_is_consistent_whatever_the_data(seed):
    """Random walks have nothing to learn. Whichever way it goes, the reported numbers must be coherent."""
    steps = np.random.default_rng(seed).normal(0, 3, 90)
    r = F.forecast_price(make_history(100 + np.cumsum(steps), seed=seed))
    assert r["available"]
    if r["method"] == "ridge":
        assert r["mae"] <= r["baseline_mae"] * (1 - F.MIN_SKILL) + 1e-9
    else:
        assert r["predicted_price"] == r["current_price"] and r["mae"] == r["baseline_mae"]
        assert r["message"]
    assert r["interval_low"] <= r["predicted_price"] <= r["interval_high"]
    assert r["interval_low"] >= 0


def test_prediction_cannot_extrapolate_beyond_observed_moves():
    h = make_history(ar_prices(120, 0.0, seed=2), seed=2)
    h.loc[h.index[-1], ["active_listings", "credits_available", "credits_traded"]] = [1e6, 1e9, 1e9]   # absurd inputs
    r = F.forecast_price(h)
    f = build_price_frame(h)
    obs = f.loc[f["ready"] & f["target_ret"].notna(), "target_ret"]
    cur = r["current_price"]
    assert cur * (1 + obs.min()) - 0.01 <= r["predicted_price"] <= cur * (1 + obs.max()) + 0.01


def test_irregular_trading_days_are_supported():
    rnd = np.random.default_rng(3)
    days = np.cumsum(rnd.integers(1, 6, 60))
    dates = (pd.Timestamp("2026-01-01") + pd.to_timedelta(days, unit="D")).strftime("%Y-%m-%d")
    r = F.forecast_price(make_history(ar_prices(60, 0.0, seed=3), dates=dates))
    assert r["available"]


def test_demo_database_is_honest_about_lacking_data(db_path):
    r = F.get_price_prediction(db_path)           # the seeded demo has only 4 trading days
    assert r["available"] is False and "17" in r["message"] and "have 4" in r["message"]
