import sqlite3
from app import dialect
from datetime import datetime, timezone

import pytest

import simulate
from app import create_app
from app.db import connect
from app.ml.data import load_market_history
from app.ml.forecast import MIN_DAYS, get_price_prediction
from app.ml.outlook import market_outlook
from app.services.integrity import check_invariants
from tests.conftest import login


@pytest.fixture(scope="module")
def sim_db(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("sim") / "sim.db")
    res = simulate.run(path, days=30, seed_value=11, admin_password="admin-pass-123")
    return path, res


def test_simulation_leaves_consistent_books(sim_db):
    path, res = sim_db
    assert res["invariant_problems"] == []
    conn = connect(path)
    assert check_invariants(conn) == []
    conn.close()


def test_simulated_history_is_long_enough_to_forecast(sim_db):
    path, res = sim_db
    assert res["trading_days"] >= MIN_DAYS
    r = get_price_prediction(path)
    assert r["available"] and r["method"] in ("ridge", "naive") and r["backtest_points"] >= 5


def test_no_row_for_real_today_unless_real_trades_exist(sim_db):
    path, _ = sim_db
    today = datetime.now(timezone.utc).date().isoformat()
    conn = dialect.connect(path)
    assert conn.execute("SELECT COUNT(*) FROM Market_History WHERE trade_date=?", (today,)).fetchone()[0] == 0
    assert conn.execute("SELECT MAX(trade_date) FROM Market_History").fetchone()[0] < today
    conn.close()


def test_simulated_trades_are_backdated_onto_their_own_days(sim_db):
    path, _ = sim_db
    conn = dialect.connect(path)
    days = conn.execute("SELECT COUNT(DISTINCT DATE(created_at)) FROM Credit_Transaction").fetchone()[0]
    hist = conn.execute("SELECT COUNT(*) FROM Market_History").fetchone()[0]
    assert days == hist >= 20
    conn.close()


def test_emission_history_has_the_right_shape_and_no_double_counting(sim_db):
    path, res = sim_db
    conn = connect(path)
    for est_id, _ in res["emission_trends"]:
        row = conn.execute("SELECT activity_count, actual_emission FROM Carbon_Report_View WHERE est_id=?", (est_id,)).fetchone()
        real = conn.execute("SELECT COUNT(*), SUM(er.emission_kg) FROM Emission_Record er JOIN Activity_Data a USING(activity_id) WHERE a.est_id=?", (est_id,)).fetchone()
        assert row["activity_count"] == real[0] == 18
        assert row["actual_emission"] == pytest.approx(real[1], abs=0.01)
    out = [r for r in market_outlook(conn)["establishments"] if r["available"]]
    assert len(out) == 6 and all(r["n_periods"] == 18 for r in out)
    assert {r["trend"] for r in out} == {"rising", "flat", "falling"}
    conn.close()


def test_balances_survive_app_startup(sim_db):
    """Startup recomputes wallets from generated credits + the trade ledger; simulated funding must survive that."""
    path, _ = sim_db
    before = dialect.connect(path).execute("SELECT est_id, ROUND(available_credit,6), ROUND(reserved_credit,6) FROM Credit_Wallet ORDER BY est_id").fetchall()
    create_app({"DATABASE": path, "TESTING": True})
    after = dialect.connect(path).execute("SELECT est_id, ROUND(available_credit,6), ROUND(reserved_credit,6) FROM Credit_Wallet ORDER BY est_id").fetchall()
    assert before == after


def test_same_seed_gives_the_same_market(tmp_path):
    a = simulate.run(str(tmp_path / "a.db"), days=15, seed_value=3)
    b = simulate.run(str(tmp_path / "b.db"), days=15, seed_value=3)
    ha, hb = (load_market_history(dialect.connect(p)) for p in (a["db"], b["db"]))
    assert ha.equals(hb) and a["transactions"] == b["transactions"]


def test_refuses_a_window_that_overlaps_the_demo_trades(tmp_path):
    with pytest.raises(SystemExit, match="max is"):
        simulate.run(str(tmp_path / "x.db"), days=500, seed_value=1)


def test_outlook_page_renders_forecasts_for_the_simulated_market(sim_db):
    path, _ = sim_db
    app = create_app({"DATABASE": path, "TESTING": True, "CSRF_ENABLED": False})
    c = app.test_client()
    assert login(c, "admin", "admin-pass-123").status_code == 302
    html = c.get("/outlook").get_data(as_text=True)
    assert "AI Outlook" in html and "Emission outlook by establishment" in html
    assert "rising" in html and "falling" in html and "Market pressure" in html
    assert "backtest" in html.lower() or "Backtest" in html
    trade = c.get("/trade").get_data(as_text=True)
    assert "AI Market Forecast" in trade and "range" in trade


def test_outlook_page_requires_login_and_explains_missing_data_on_the_plain_demo(app):
    anon = app.test_client()
    assert anon.get("/outlook").status_code == 302
    admin = app.test_client(); login(admin, "admin", "admin-pass-123")
    html = admin.get("/outlook").get_data(as_text=True)
    assert "Need at least" in html and "too few periods" in html


def test_simulated_trades_form_a_valid_ledger_and_a_usable_reference_price(sim_db):
    from app.services import ledger
    from app.services.pricing import reference_price
    path, res = sim_db
    conn = connect(path)
    chain = ledger.verify_chain(conn)
    assert chain["ok"] and chain["blocks"] == res["transactions"] and chain["unledgered"] == 0
    r = reference_price(conn)
    assert r["available"] and r["anchor_source"] == "vwap" and r["n_trades_used"] == 20
    assert r["low"] <= r["reference_price"] <= r["high"]
    conn.close()
