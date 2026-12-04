import sqlite3

import pytest

from app.db import connect
from app.ml.emissions import (MIN_PERIODS, forecast_series, parse_period, period_label)
from app.ml.outlook import emission_outlook, market_outlook


def months(start_year, start_month, n):
    out, t = [], start_year * 12 + start_month - 1
    for k in range(n):
        out.append(period_label("month", t + k))
    return out


# ------------------------------------------------------------------ periods
@pytest.mark.parametrize("label,expected", [
    ("2025", ("year", 2025)), ("2025-03", ("month", 2025 * 12 + 2)), (" 2025-12 ", ("month", 2025 * 12 + 11)),
    ("2025-13", None), ("2025-00", None), ("abc", None), ("25", None), ("2025/03", None), ("", None)])
def test_parse_period(label, expected):
    assert parse_period(label) == expected


def test_period_labels_roll_over_correctly():
    kind, t = parse_period("2025-12")
    assert period_label(kind, t + 1) == "2026-01"
    assert period_label("year", 2025 + 1) == "2026"


# ------------------------------------------------------------------ forecasting
def test_perfect_linear_trend_is_recovered_exactly():
    periods = months(2025, 1, 12)
    values = [100 + 10 * k for k in range(12)]
    r = forecast_series(periods, values, actual_total=0, allowed_limit=1e9)
    assert r["available"] and r["trend"] == "rising"
    assert r["slope_per_period_kg"] == 10.0
    assert r["next_period"] == "2026-01" and r["next_emission_kg"] == 220.0
    assert r["next_low_kg"] == r["next_high_kg"] == 220.0       # zero residual -> zero-width interval
    assert [s["emission_kg"] for s in r["steps"][:2]] == pytest.approx([220.0, 230.0])


def test_breach_arithmetic():
    # constant 6/period, 90 emitted so far, limit 100: cumulative 96 (ok) then 102 (breach) -> period 2
    r = forecast_series(months(2025, 1, 3), [6, 6, 6], actual_total=90, allowed_limit=100)
    assert r["breach_in_periods"] == 2 and r["breach_period"] == "2025-05"
    assert r["already_in_deficit"] is False
    assert r["projected_deficit_next_kg"] == 0.0


def test_already_over_limit():
    r = forecast_series(months(2025, 1, 3), [6, 6, 6], actual_total=120, allowed_limit=100)
    assert r["already_in_deficit"] is True and r["breach_in_periods"] == 0 and r["breach_period"] is None
    assert r["projected_deficit_next_kg"] == 26.0                  # 120 + 6 - 100


def test_no_breach_within_horizon():
    r = forecast_series(months(2025, 1, 3), [6, 6, 6], actual_total=0, allowed_limit=1e6, horizon=6)
    assert r["breach_in_periods"] is None and r["breach_period"] is None


def test_falling_trend_is_clipped_at_zero_and_never_breaches():
    r = forecast_series(months(2025, 1, 3), [30, 20, 10], actual_total=60, allowed_limit=100)
    assert r["trend"] == "falling"
    assert all(s["emission_kg"] >= 0 and s["low"] >= 0 for s in r["steps"])
    assert r["next_emission_kg"] == 0.0 and r["breach_in_periods"] is None


def test_too_few_periods():
    r = forecast_series(months(2025, 1, MIN_PERIODS - 1), [1, 2], 0, 100)
    assert r["available"] is False and "3" in r["message"]


def test_unparseable_periods_are_ignored_and_counted():
    r = forecast_series(["2025-01", "2025-02", "2025-03", "Q1 2025", "2025-13"], [1, 2, 3, 99, 99], 0, 1e6)
    assert r["available"] and r["n_periods"] == 3 and r["ignored_periods"] == 2
    assert forecast_series(["x", "y"], [1, 2], 0, 100)["available"] is False


def test_mixed_granularity_uses_the_dominant_format():
    r = forecast_series(["2025-01", "2025-02", "2025-03", "2025-04", "2024"], [1, 2, 3, 4, 500], 0, 1e6)
    assert r["granularity"] == "month" and r["n_periods"] == 4 and r["ignored_periods"] == 1


def test_calendar_gaps_use_real_time_not_row_order():
    # March is missing: points sit at t = 0, 1, 3. Next period is May, not April.
    r = forecast_series(["2025-01", "2025-02", "2025-04"], [10, 20, 40], 0, 1e9)
    assert r["next_period"] == "2025-05"


def test_annual_series():
    r = forecast_series(["2022", "2023", "2024"], [100, 110, 120], 0, 1e9)
    assert r["granularity"] == "year" and r["next_period"] == "2025" and r["next_emission_kg"] == 130.0


def test_confidence_grows_with_history():
    short = forecast_series(months(2025, 1, 4), [1, 2, 3, 5], 0, 1e9)
    long = forecast_series(months(2025, 1, 14), list(range(14)), 0, 1e9)
    assert (short["confidence"], long["confidence"]) == ("low", "higher")


# ------------------------------------------------------------------ outlook over the database
def _add_monthly_activity(conn, est_id, values, source_id=3):
    factor = conn.execute("SELECT factor_value FROM Emission_Factor WHERE source_id=?", (source_id,)).fetchone()[0]
    for period, kg in zip(months(2025, 1, len(values)), values):
        conn.execute("INSERT INTO Activity_Data (est_id, source_id, quantity, period) VALUES (?,?,?,?)",
                     (est_id, source_id, kg / factor, period))
    conn.commit()


@pytest.fixture
def conn(db_path):
    c = connect(db_path)
    yield c
    c.close()


def _fresh_establishment(conn):
    return conn.execute(
        "SELECT est_id FROM Establishment e WHERE NOT EXISTS (SELECT 1 FROM Activity_Data a WHERE a.est_id=e.est_id) "
        "ORDER BY est_id LIMIT 1").fetchone()[0]


def test_outlook_picks_up_new_establishment_history(conn):
    est = _fresh_establishment(conn)
    _add_monthly_activity(conn, est, [100, 110, 120, 130, 140, 150])
    out = {r["est_id"]: r for r in emission_outlook(conn)}
    assert out[est]["available"] and out[est]["n_periods"] == 6 and out[est]["trend"] == "rising"
    assert out[est]["next_emission_kg"] == pytest.approx(160, abs=0.5)


def test_outlook_ignores_establishments_without_enough_history(conn):
    out = emission_outlook(conn)
    assert all(not r["available"] for r in out)               # demo data: <3 periods each
    assert all("Need at least" in r["message"] for r in out)


def test_market_pressure_labels(conn):
    conn.execute("DELETE FROM Credit_Listing")
    m = market_outlook(conn)
    needed = m["credits_needed_next"]
    assert needed > 0 and m["pressure"] is None and "nothing listed" in m["pressure_label"]

    seller = conn.execute("SELECT est_id FROM Establishment LIMIT 1").fetchone()[0]

    def list_credits(amount):
        conn.execute("DELETE FROM Credit_Listing")
        conn.execute("INSERT INTO Credit_Listing (seller_est_id, credit_amount, remaining_credit, price_per_credit) "
                     "VALUES (?,?,?,?)", (seller, amount, amount, 1))
        conn.commit()
        return market_outlook(conn)

    assert list_credits(needed * 0.5)["pressure_label"] == "Tight"       # supply covers half the demand
    assert list_credits(needed * 1.5)["pressure_label"] == "Balanced"
    assert list_credits(needed * 5)["pressure_label"] == "Loose"


def test_demand_uses_projected_deficit_for_forecastable_establishments(conn):
    est = _fresh_establishment(conn)
    allowed = conn.execute("SELECT allowed_limit FROM Carbon_Report_View WHERE est_id=?", (est,)).fetchone()[0]
    now_before = market_outlook(conn)["credits_needed_now"]
    per = allowed / 4                                            # 4 flat periods of 25% -> next one crosses the limit
    _add_monthly_activity(conn, est, [per, per, per])            # 3 periods = 75% of the limit
    m = market_outlook(conn)
    r = next(x for x in m["establishments"] if x["est_id"] == est)
    assert r["breach_in_periods"] == 2 and r["projected_deficit_next_kg"] == 0   # 75%+25% = limit, not over
    assert m["credits_needed_now"] == pytest.approx(now_before)   # nobody new is in deficit yet


def test_flat_trend_band():
    periods = months(2025, 1, 12)
    noisy_flat = [200 + d for d in (0.2, -0.3, 0.1, -0.2, 0.3, -0.1, 0.2, -0.3, 0.1, -0.2, 0.3, -0.1)]
    assert forecast_series(periods, noisy_flat, 0, 1e9)["trend"] == "flat"
    assert forecast_series(periods, [100 + 5 * k for k in range(12)], 0, 1e9)["trend"] == "rising"
    assert forecast_series(periods, [200 - 5 * k for k in range(12)], 0, 1e9)["trend"] == "falling"


# ------------------------------------------------------------------ annual mode: the running total restarts every 1 January
def test_annual_mode_restarts_the_total_when_the_year_turns():
    # constant 10 per month, 100 so far this year, allowance 130: Nov 110, Dec 120, then 2027 starts again at 10, 20, ...
    r = forecast_series(months(2026, 1, 10), [10] * 10, actual_total=100, allowed_limit=130, horizon=6, annual=True)
    assert [round(s["cumulative_kg"]) for s in r["steps"]] == [110, 120, 10, 20, 30, 40]
    assert r["breach_in_periods"] is None                                    # never over 130 in any single year
    old = forecast_series(months(2026, 1, 10), [10] * 10, actual_total=100, allowed_limit=130, horizon=6)
    assert old["breach_in_periods"] == 4                                     # the cumulative reading adds 2027 to 2026 and breaches


def test_annual_mode_still_catches_a_real_breach_inside_the_year():
    r = forecast_series(months(2026, 1, 10), [10] * 10, actual_total=100, allowed_limit=115, horizon=6, annual=True)
    assert r["breach_in_periods"] == 2 and r["breach_period"] == "2026-12"


def test_annual_mode_for_yearly_series_compares_each_year_with_the_allowance():
    r = forecast_series(["2022", "2023", "2024", "2025"], [100, 100, 100, 100], actual_total=100, allowed_limit=150, horizon=3, annual=True)
    assert [round(s["cumulative_kg"]) for s in r["steps"]] == [100, 100, 100] and r["breach_in_periods"] is None
    r = forecast_series(["2022", "2023", "2024", "2025"], [100, 100, 100, 100], actual_total=100, allowed_limit=90, horizon=3, annual=True)
    assert r["already_in_deficit"] is True and r["breach_in_periods"] == 0
