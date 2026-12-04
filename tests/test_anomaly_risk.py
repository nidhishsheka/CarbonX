import glob
import re

import numpy as np
import pytest

from app.db import connect
from app.services import anomaly as A
from app.services import risk as R
from tests.conftest import login
from tests.test_ml_emissions import months

# ------------------------------------------------------------------ emission outliers
def series(values, n=None):
    return months(2025, 1, len(values)), values


def flagged(values, **kw):
    p, v = series(values)
    return A.emission_outliers(1, "Acme", p, v)


def test_clean_noisy_series_has_no_alerts():
    rnd = np.random.default_rng(1)
    assert flagged(list(100 + rnd.normal(0, 3, 24))) == []


def test_a_spike_is_flagged_on_the_right_period_with_evidence():
    v = [100 + 0.5 * i for i in range(18)]
    v[9] = 900
    out = flagged(v)
    assert len(out) == 1 and out[0]["evidence"]["period"] == "2025-10"
    a = out[0]
    assert a["severity"] == "high" and a["evidence"]["reported_kg"] == 900 and a["evidence"]["z"] > 0
    assert "above" in a["message"] and a["est_ids"] == [1]


def test_a_dip_is_flagged_as_below():
    v = [500 + i for i in range(12)]
    v[4] = 20
    out = flagged(v)
    assert [a["evidence"]["period"] for a in out] == ["2025-05"] and "below" in out[0]["message"]


def test_perfect_line_plus_one_outlier_is_still_caught_and_only_that_one():
    v = [100 + 10 * i for i in range(12)]
    v[7] += 400
    out = flagged(v)
    assert [a["evidence"]["period"] for a in out] == ["2025-08"]


def test_float_noise_on_a_perfect_line_is_not_an_anomaly():
    assert flagged([100 + 10 * i + 1e-9 * (i % 2) for i in range(12)]) == []


def test_microscopic_deviations_on_an_otherwise_exact_line_are_not_anomalies():
    """Most residuals are exactly 0 (MAD = 0), so only the practical-significance floor stops a 0.001 kg wobble
    from looking infinitely many standard deviations out."""
    v = [100.0 + 10 * i for i in range(14)]
    v[3] += 0.001
    v[9] -= 0.002
    assert flagged(v) == []


def test_a_steady_trend_is_not_an_anomaly():
    assert flagged([100 * 1.05 ** i for i in range(18)]) == []                 # fast growth, but smooth


def test_two_outliers_both_flagged():
    v = [200.0] * 14
    v[3], v[10] = 1200, 5
    assert len(flagged(v)) == 2


def test_short_series_gives_no_alerts():
    assert flagged([100, 100, 100, 100, 9000]) == []                           # fewer than MIN_PERIODS


def test_unparseable_periods_are_ignored():
    p, v = months(2025, 1, 8) + ["Q1", "n/a"], [100.0] * 8 + [9999, 9999]
    assert A.emission_outliers(1, "Acme", p, v) == []


# ------------------------------------------------------------------ trade anomalies
def trade(i, seller=1, buyer=2, qty=5.0, price=100.0, day=1):
    return {"id": i, "seller": seller, "buyer": buyer, "seller_name": f"E{seller}", "buyer_name": f"E{buyer}",
            "qty": qty, "price": price, "day": f"2026-01-{day:02d}", "day_n": 739000 + day}


def kinds(alerts):
    return sorted(a["kind"] for a in alerts)


def base_market(n=12, price=100.0):
    rnd = np.random.default_rng(0)
    return [trade(i, seller=3 + i % 3, buyer=7 + i % 2, price=price + float(rnd.normal(0, 1)), day=1 + i // 4) for i in range(1, n + 1)]


def test_price_outlier_flagged_with_severity_by_size():
    mild = base_market() + [trade(99, price=125.0, day=5)]
    huge = base_market() + [trade(99, price=300.0, day=5)]
    crash = base_market() + [trade(99, price=30.0, day=5)]
    a_mild = [a for a in A.trade_anomalies(mild) if a["kind"] == "price_outlier"]
    assert len(a_mild) == 1 and a_mild[0]["severity"] == "medium" and a_mild[0]["evidence"]["transaction_id"] == 99
    assert [a["severity"] for a in A.trade_anomalies(huge) if a["kind"] == "price_outlier"] == ["high"]
    assert [a["severity"] for a in A.trade_anomalies(crash) if a["kind"] == "price_outlier"] == ["high"]


def test_small_price_moves_in_a_tight_market_are_not_flagged():
    t = [trade(i, seller=3 + i % 3, buyer=7 + i % 2, price=100.0, day=1 + i // 4) for i in range(1, 13)]
    assert [a for a in A.trade_anomalies(t + [trade(99, price=102.0, day=5)]) if a["kind"] == "price_outlier"] == []


def test_ten_percent_move_in_a_perfectly_flat_market_is_not_an_anomaly_but_twenty_is():
    """z-score alone would flag a 10% move when every prior price is identical; the 15% floor keeps it practical."""
    flat = [trade(i, seller=3 + i % 3, buyer=7 + i % 2, price=100.0, day=1 + i // 4) for i in range(1, 13)]
    pick = lambda p: [a for a in A.trade_anomalies(flat + [trade(99, price=p, day=5)]) if a["kind"] == "price_outlier"]
    assert pick(110.0) == [] and pick(90.0) == []
    assert len(pick(120.0)) == 1 and len(pick(80.0)) == 1


def test_price_rule_needs_history():
    few = [trade(i, price=100.0, seller=3, buyer=4) for i in range(1, 6)]
    assert [a for a in A.trade_anomalies(few + [trade(99, price=900.0)]) if a["kind"] == "price_outlier"] == []


def test_round_trip_detected_but_weak_evidence_is_low_severity():
    t = [trade(1, 1, 2, qty=5, day=1), trade(2, 2, 1, qty=5.5, day=2)]
    out = [a for a in A.trade_anomalies(t) if a["kind"] == "round_trip"]
    assert len(out) == 1 and out[0]["severity"] == "low" and out[0]["est_ids"] == [1, 2]
    assert out[0]["evidence"]["transactions"] == [1, 2] and "by chance" in out[0]["message"]


@pytest.mark.parametrize("second", [
    dict(qty=9.0, day=2),            # very different quantity
    dict(qty=5.0, day=6),            # too long after
    dict(qty=5.0, day=2, flip=False)])   # same direction is not a round trip
def test_round_trip_negatives(second):
    flip = second.pop("flip", True)
    a, b = (2, 1) if flip else (1, 2)
    t = [trade(1, 1, 2, qty=5, day=1), trade(2, a, b, **second)]
    assert [x for x in A.trade_anomalies(t) if x["kind"] == "round_trip"] == []


def test_repeated_round_trips_escalate():
    def rt(n):
        t, i = [], 1
        for k in range(n):
            t += [trade(i, 1, 2, qty=5, day=1 + 5 * k), trade(i + 1, 2, 1, qty=5, day=2 + 5 * k)]
            i += 2
        return [a for a in A.trade_anomalies(t) if a["kind"] == "round_trip"]
    assert rt(1)[0]["severity"] == "low"
    assert rt(2)[0]["severity"] == "medium"
    assert rt(4)[0]["severity"] == "high"


def test_burst_activity():
    medium = [trade(i, seller=1, buyer=10 + i, day=3) for i in range(1, 9)]
    high = [trade(i, seller=1, buyer=10 + i, day=3) for i in range(1, 16)]
    spread = [trade(i, seller=1, buyer=10 + i, day=i) for i in range(1, 16)]
    pick = lambda ts: [a for a in A.trade_anomalies(ts) if a["kind"] == "burst" and a["evidence"]["est_id"] == 1]
    assert pick(medium)[0]["severity"] == "medium" and pick(high)[0]["severity"] == "high" and pick(spread) == []


def test_concentration():
    one_partner = [trade(i, seller=1, buyer=2, qty=1 + i, price=100.0 + i, day=i) for i in range(1, 8)]
    out = [a for a in A.trade_anomalies(one_partner) if a["kind"] == "concentration"]
    assert out and out[0]["severity"] == "low"
    mixed = [trade(i, seller=1, buyer=2 + i % 4, qty=1 + i, price=100.0 + i, day=i) for i in range(1, 8)]
    assert [a for a in A.trade_anomalies(mixed) if a["kind"] == "concentration"] == []
    assert [a for a in A.trade_anomalies(one_partner[:4]) if a["kind"] == "concentration"] == []


def test_alerts_are_json_serialisable_and_sorted_by_severity(db_path):
    import json
    conn = connect(db_path)
    alerts = A.all_alerts(conn)
    json.dumps(alerts)
    order = [A.SEVERITY_ORDER[a["severity"]] for a in alerts]
    assert order == sorted(order)


def test_the_real_demo_data_contains_a_genuine_price_outlier(db_path):
    """Original demo trade at 500 vs a median of ~120 for the trades before it."""
    out = [a for a in A.all_alerts(connect(db_path)) if a["kind"] == "price_outlier"]
    assert out and out[0]["evidence"]["price"] == 500.0 and out[0]["severity"] == "high"


# ------------------------------------------------------------------ risk components
@pytest.mark.parametrize("actual,allowed,expected", [
    (0, 100, 0), (50, 100, 0), (75, 100, 12.5), (100, 100, 25), (112.5, 100, 30), (125, 100, 35), (900, 100, 35)])
def test_position_points(actual, allowed, expected):
    assert R._position(allowed, actual)[0] == pytest.approx(expected)


def test_position_with_no_limit():
    assert R._position(0, 5)[0] == 35 and R._position(0, 0)[0] == 0


def fc(breach, trend="rising", horizon=6):
    return {"available": True, "breach_in_periods": breach, "trend": trend, "horizon": horizon}


@pytest.mark.parametrize("forecast,activity,expected", [
    (fc(0), True, 25), (fc(0, "falling"), True, 15), (fc(1), True, 20), (fc(3), True, 20), (fc(4), True, 10),
    (fc(6), True, 10), (fc(None), True, 0), (None, True, 5), ({"available": False}, True, 5), (None, False, 0)])
def test_trajectory_points(forecast, activity, expected):
    assert R._trajectory(forecast, activity)[0] == expected


def test_volatility_points():
    assert R._volatility([100, 100, 100, 100])[0] == 0
    assert R._volatility([50, 150, 50, 150])[0] == 10                # CV > 0.5 caps at 10
    assert R._volatility([100, 200, 100])[0] == 0                    # too few periods to judge
    mid = R._volatility([90, 110, 90, 110])[0]
    assert 0 < mid < 10


@pytest.mark.parametrize("wallet,expected", [(0, 10), (1.0, 5), (2.0, 0), (50, 0)])
def test_coverage_points(wallet, expected):
    assert R._coverage(allowed=1000, actual=3000, wallet_credits=wallet)[0] == pytest.approx(expected)   # deficit = 2 credits


def test_coverage_without_deficit():
    assert R._coverage(1000, 500, 0)[0] == 0


def al(sev):
    return {"severity": sev, "kind": "price_outlier", "est_ids": [1]}


def test_behaviour_points_and_cap():
    assert R._behaviour([])[0] == 0
    assert R._behaviour([al("low")])[0] == 2
    assert R._behaviour([al("high"), al("medium")])[0] == 15
    assert R._behaviour([al("high")] * 5)[0] == 20


@pytest.mark.parametrize("score,band", [(0, "Low"), (30, "Low"), (31, "Medium"), (60, "Medium"), (61, "High"),
                                        (80, "High"), (81, "Critical"), (100, "Critical")])
def test_band_boundaries(score, band):
    assert R.band_for(score) == band


def test_worst_case_is_exactly_100_and_components_sum_to_the_score():
    r = R.score_establishment(1000, 5000, fc(0), [10, 500, 10, 500, 10], 0.0, [al("high")] * 3)
    assert r["score"] == 100 and r["band"] == "Critical"
    assert sum(c["max"] for c in r["components"]) == 100
    typical = R.score_establishment(1000, 800, fc(4), [100, 110, 95, 105], 0.0, [al("low")])
    assert typical["score"] == round(sum(c["points"] for c in typical["components"]))
    assert all(0 <= c["points"] <= c["max"] for c in typical["components"])


def test_score_never_decreases_as_emissions_rise():
    scores = [R.score_establishment(1000, a, fc(0 if a > 1000 else None), [100, 110, 100, 105], 0.0, [])["score"]
              for a in range(0, 3000, 100)]
    assert scores == sorted(scores)


def test_a_clean_establishment_scores_low():
    r = R.score_establishment(10000, 1500, fc(None), [100, 105, 98, 102, 100, 99], 5.0, [])
    assert r["score"] <= 5 and r["band"] == "Low"


# ------------------------------------------------------------------ over the database
def test_risk_overview_over_the_demo(db_path):
    rows = R.risk_overview(connect(db_path))
    assert len(rows) == 28
    assert [r["score"] for r in rows] == sorted((r["score"] for r in rows), reverse=True)
    assert rows[0]["est_name"] == "Blue Electronics" and rows[0]["band"] == "Medium"
    nodata = [r for r in rows if not r["has_data"]]
    assert nodata and all(c["points"] == 0 for r in nodata if r["n_alerts"] == 0 for c in r["components"])


def test_templates_load_no_third_party_scripts():
    for f in glob.glob("app/templates/*.html"):
        html = open(f).read()
        assert not re.search(r'<script[^>]+src="https?://', html), f
