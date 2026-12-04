import json
from app import dialect
import sqlite3

import pytest

from app import create_app
from app.services import trading as T
from tests.conftest import login


@pytest.fixture
def admin(app):
    c = app.test_client()
    assert login(c, "admin", "admin-pass-123").status_code == 302
    return c


# ------------------------------------------------------------------ API
@pytest.mark.parametrize("path", ["/api/v1/pricing/reference", "/api/v1/ledger/verify", "/api/v1/ledger/blocks"])
def test_api_requires_login_and_answers_json_401(app, path):
    r = app.test_client().get(path)
    assert r.status_code == 401 and r.is_json and "authentication" in r.get_json()["error"]


def test_api_pricing_reference(admin):
    j = admin.get("/api/v1/pricing/reference").get_json()
    assert j["available"] is True and j["reference_price"] > 0
    assert {"anchor", "pressure", "forecast", "low", "high", "confidence", "notes"} <= set(j)
    assert j["low"] <= j["reference_price"] <= j["high"]


def test_api_ledger_verify_and_blocks(admin):
    v = admin.get("/api/v1/ledger/verify").get_json()
    assert v["ok"] is True and v["blocks"] == 10 and len(v["head"]) == 64 and v["problems"] == []
    blocks = admin.get("/api/v1/ledger/blocks?limit=3").get_json()
    assert len(blocks) == 3 and blocks[0]["block_id"] == 10 and blocks[0]["source"] == "backfill"
    assert admin.get("/api/v1/ledger/blocks?limit=abc").status_code == 400
    assert len(admin.get("/api/v1/ledger/blocks?limit=99999").get_json()) == 10     # clamped, not an error


def test_api_reports_tampering(admin, app, db_path):
    c = dialect.connect(db_path)
    c.execute("DROP TRIGGER credit_tx_locked_update")
    c.execute("UPDATE Credit_Transaction SET price_per_credit = 1 WHERE transaction_id = (SELECT MIN(transaction_id) FROM Credit_Transaction)")
    c.commit(); c.close()
    v = admin.get("/api/v1/ledger/verify").get_json()
    assert v["ok"] is False and any("price_per_credit" in p for p in v["problems"])


# ------------------------------------------------------------------ pages
def test_ledger_page_verified(admin):
    html = admin.get("/ledger").get_data(as_text=True)
    assert "Trade Ledger" in html and "Verified: 10 block(s)" in html and "backfill" in html
    assert "Head hash" in html


def test_ledger_page_shows_failure_loudly(admin, db_path):
    c = dialect.connect(db_path)
    c.execute("DROP TRIGGER credit_tx_locked_delete"); c.execute("DROP TRIGGER trade_block_no_delete")
    c.execute("DELETE FROM Trade_Block WHERE block_id = 3"); c.commit(); c.close()
    html = admin.get("/ledger").get_data(as_text=True)
    assert "Verification FAILED" in html and "numbering broken" in html


def test_ledger_requires_login(app):
    assert app.test_client().get("/ledger").status_code == 302


def test_trade_page_shows_reference_price_and_is_honest_about_staleness(admin):
    html = admin.get("/trade").get_data(as_text=True)
    assert "Reference Price" in html and "Suggested price" in html and "Advisory only" in html
    assert "days ago" in html                                  # the demo's latest trade is old


def test_outlook_page_explains_the_reference_price(admin):
    html = admin.get("/outlook").get_data(as_text=True)
    assert "Reference price" in html and "Demand/supply pressure" in html and "judgement calls" in html


def test_new_trades_show_up_in_the_ledger_page_and_api(admin, app, db_path):
    from app.db import connect
    conn = connect(db_path)
    from tests.walletfx import set_balance
    conn.execute("UPDATE Credit_Wallet SET reserved_credit = 0"); conn.commit(); set_balance(conn, [1, 2], 50)
    lid = T.create_listing(conn, 1, 5, 99.0)["id"]
    T.buy_from_listing(conn, lid, 2, 2)
    conn.close()
    v = admin.get("/api/v1/ledger/verify").get_json()
    assert v["ok"] and v["blocks"] == 11
    newest = admin.get("/api/v1/ledger/blocks?limit=1").get_json()[0]
    assert newest["source"] == "live" and newest["credits"] == 2 and newest["price"] == 99.0
    assert "Verified: 11 block(s)" in admin.get("/ledger").get_data(as_text=True)
