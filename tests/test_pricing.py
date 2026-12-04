import math

import numpy as np
import pytest

from app.db import connect
from app.services import pricing as P
from app.services import trading as T
from app.services.pricing import (compute_reference, forecast_nudge, pressure_adjustment,
                                  reference_price)
from tests.test_engine import book     # noqa: F401  (fixture reuse)

RIDGE = {"available": True, "method": "ridge", "predicted_price": 110.0}
NAIVE = {"available": True, "method": "naive", "predicted_price": 110.0}


def ref(anchor=100.0, source="vwap", prices=None, needed=10, listed=10, forecastable=3, forecast=None, n=20, age=1):
    return compute_reference(anchor, source, prices if prices is not None else [100.0] * n,
                             needed, listed, forecastable, forecast, n_trades=n, age_days=age)


# ------------------------------------------------------------------ pressure
def test_balanced_market_has_no_pressure_adjustment():
    assert pressure_adjustment(10, 10) == 0.0
    assert ref(needed=10, listed=10)["reference_price"] == 100.0


def test_pressure_is_monotonic_in_demand_per_listed_credit():
    adjs = [pressure_adjustment(n, 10) for n in (0, 1, 5, 10, 20, 100, 10_000)]
    assert adjs == sorted(adjs) and len(set(adjs)) == len(adjs)


def test_pressure_is_bounded_at_ten_percent():
    for needed, listed in [(1e9, 1), (1, 1e9), (5, 0), (0, 5), (3, 3)]:
        assert -P.MAX_PRESSURE_ADJ <= pressure_adjustment(needed, listed) <= P.MAX_PRESSURE_ADJ


@pytest.mark.parametrize("needed,listed,expected", [(5, 0, 0.10), (0, 5, -0.10), (0, 0, 0.0)])
def test_pressure_edge_cases(needed, listed, expected):
    assert pressure_adjustment(needed, listed) == pytest.approx(expected)


def test_pressure_exact_formula():
    # r = 2 -> (4-1)/(4+1) = 0.6 -> 6%
    assert pressure_adjustment(20, 10) == pytest.approx(0.06)
    assert ref(needed=20, listed=10)["reference_price"] == 106.0
    assert ref(needed=5, listed=10)["reference_price"] == 94.0         # r = .5 -> -0.6 -> -6%


def test_weak_demand_signal_counts_half():
    full = ref(needed=20, listed=10, forecastable=2)["pressure"]
    weak = ref(needed=20, listed=10, forecastable=0)["pressure"]
    assert full["weight"] == 1.0 and weak["weight"] == 0.5
    assert weak["adjustment_pct"] == pytest.approx(full["adjustment_pct"] / 2)
    assert any("counts half" in n for n in ref(forecastable=0)["notes"])


# ------------------------------------------------------------------ forecast nudge
def test_validated_forecast_nudges_but_is_capped():
    assert forecast_nudge(RIDGE, 100.0) == pytest.approx(0.05)          # +10% forecast x 0.5 weight = 5% (= cap)
    assert forecast_nudge({**RIDGE, "predicted_price": 103.0}, 100.0) == pytest.approx(0.015)
    assert forecast_nudge({**RIDGE, "predicted_price": 1000.0}, 100.0) == pytest.approx(P.MAX_FORECAST_NUDGE)
    assert forecast_nudge({**RIDGE, "predicted_price": 1.0}, 100.0) == pytest.approx(-P.MAX_FORECAST_NUDGE)


def test_unvalidated_or_missing_forecast_is_ignored():
    assert forecast_nudge(NAIVE, 100.0) == 0.0
    assert forecast_nudge({"available": False, "message": "x"}, 100.0) == 0.0
    assert forecast_nudge(None, 100.0) == 0.0
    r = ref(forecast=NAIVE)
    assert r["forecast"]["used"] is False and any("naive baseline" in n for n in r["notes"])


def test_forecast_and_pressure_combine_multiplicatively():
    r = ref(needed=20, listed=10, forecast={**RIDGE, "predicted_price": 103.0})
    assert r["reference_price"] == pytest.approx(100 * 1.06 * 1.015, abs=0.01)
    assert r["forecast"]["used"] is True


# ------------------------------------------------------------------ band, confidence, availability
def test_no_anchor_means_no_price():
    for a in (None, 0, -5, float("nan"), float("inf")):
        r = compute_reference(a, "vwap", [], 5, 5, 1, None)
        assert r["available"] is False and "No reference price" in r["message"]


def test_band_uses_trade_dispersion_when_enough_trades_else_five_percent():
    wide = ref(prices=[80, 120] * 10)["high"] - ref(prices=[80, 120] * 10)["low"]
    tight = ref(prices=[99, 101] * 10)["high"] - ref(prices=[99, 101] * 10)["low"]
    assert wide > tight
    few = ref(prices=[100.0, 100.0], n=2)
    assert few["low"] == pytest.approx(95.0) and few["high"] == pytest.approx(105.0)


def test_band_width_is_clamped():
    r = ref(prices=[1, 1000] * 10)
    assert r["high"] - r["low"] <= 2 * P.MAX_BAND * r["reference_price"] + 0.02
    flat = ref(prices=[100.0] * 20)
    assert flat["high"] - flat["low"] >= 2 * P.MIN_BAND * flat["reference_price"] - 0.02


def test_confidence_levels():
    assert ref(n=2, prices=[100, 100])["confidence"] == "low"
    assert ref(n=8, prices=[100.0] * 8)["confidence"] == "medium"
    assert ref(n=20)["confidence"] == "higher"
    assert ref(n=20, age=60)["confidence"] == "low" and ref(n=20, age=60)["stale"] is True
    assert ref(source="midpoint", n=0, prices=[])["confidence"] == "low"


def test_price_never_falls_below_the_floor():
    r = ref(anchor=0.001, prices=[0.001] * 20, needed=0, listed=50)
    assert r["reference_price"] >= P.MIN_PRICE and r["low"] >= P.MIN_PRICE


# ------------------------------------------------------------------ property test
def test_random_inputs_always_give_coherent_bounded_prices():
    rnd = np.random.default_rng(0)
    for _ in range(500):
        anchor = float(rnd.uniform(1, 1000))
        n = int(rnd.integers(0, 30))
        prices = list(rnd.uniform(anchor * 0.5, anchor * 1.5, n))
        forecast = rnd.choice([None, RIDGE, NAIVE, {"available": False}])
        forecast = None if forecast is None else dict(forecast, predicted_price=float(rnd.uniform(1, 2000)))
        r = compute_reference(anchor, "vwap", prices, float(rnd.uniform(0, 100)), float(rnd.uniform(0, 100)),
                              int(rnd.integers(0, 4)), forecast, n_trades=n, age_days=int(rnd.integers(0, 90)))
        assert r["available"]
        assert all(math.isfinite(r[k]) for k in ("reference_price", "low", "high"))
        assert r["low"] <= r["reference_price"] <= r["high"]
        lo = anchor * (1 - P.MAX_PRESSURE_ADJ) * (1 - P.MAX_FORECAST_NUDGE) - 0.01
        hi = anchor * (1 + P.MAX_PRESSURE_ADJ) * (1 + P.MAX_FORECAST_NUDGE) + 0.01
        assert lo <= r["reference_price"] <= hi            # bounded adjustments => bounded price


# ------------------------------------------------------------------ database inputs
def _clean_market(conn):
    conn.execute("DELETE FROM Credit_Listing"); conn.execute("DELETE FROM Credit_Bid")
    conn.execute("UPDATE Credit_Wallet SET reserved_credit = 0"); conn.commit()


def test_anchor_is_the_volume_weighted_average_of_recent_trades(book):
    conn = book.conn
    base = reference_price(conn)["n_trades_used"]
    lid = T.create_listing(conn, book.a, 10, 100.0)["id"]
    T.buy_from_listing(conn, lid, book.b, 1)                    # 1 credit @ 100
    lid2 = T.create_listing(conn, book.a, 10, 200.0)["id"]
    T.buy_from_listing(conn, lid2, book.b, 3)                   # 3 credits @ 200
    r = reference_price(conn)
    recent = conn.execute("SELECT price_per_credit p, credit_amount q FROM Credit_Transaction ORDER BY transaction_id DESC LIMIT 20").fetchall()
    assert r["anchor_source"] == "vwap"
    assert r["anchor"] == pytest.approx(sum(t["p"] * t["q"] for t in recent) / sum(t["q"] for t in recent), abs=0.01)
    assert r["n_trades_used"] == min(20, base + 2)


def test_only_the_most_recent_trades_count(book):
    conn = book.conn
    lid = T.create_listing(conn, book.a, 40, 500.0)["id"]
    for _ in range(25):
        T.buy_from_listing(conn, lid, book.b, 1)
    r = reference_price(conn)
    assert r["n_trades_used"] == P.RECENT_TRADES and r["anchor"] == pytest.approx(500.0, abs=0.01)


def test_midpoint_when_there_are_no_trades(book):
    conn = book.conn
    conn.execute("DROP TRIGGER IF EXISTS credit_tx_locked_delete"); conn.execute("DROP TRIGGER IF EXISTS trade_block_no_delete")
    conn.execute("DELETE FROM Trade_Block"); conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("DELETE FROM Credit_Transaction"); conn.commit()
    assert reference_price(conn)["available"] is False             # no trades, no orders

    T.create_listing(conn, book.a, 5, 120.0)
    assert reference_price(conn)["available"] is False             # an ask alone is not enough
    T.place_bid(conn, book.b, 5, 100.0)
    r = reference_price(conn)
    assert r["available"] and r["anchor_source"] == "midpoint" and r["anchor"] == 110.0
    assert r["confidence"] == "low" and any("midpoint" in n for n in r["notes"])


def test_more_listed_supply_lowers_the_reference_price(book):
    conn = book.conn
    T.create_listing(conn, book.a, 1, 1000.0)                   # tiny supply
    tight = reference_price(conn)["reference_price"]
    T.create_listing(conn, book.c, 40, 1000.0)                  # lots of supply
    loose = reference_price(conn)["reference_price"]
    assert loose < tight


def test_reference_price_on_the_plain_demo_database_is_flagged_stale_and_low_confidence(db_path):
    r = reference_price(connect(db_path))
    assert r["available"] and r["stale"] and r["confidence"] == "low"
    assert any("days ago" in n for n in r["notes"])
