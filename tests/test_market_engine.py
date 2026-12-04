"""Dutch-auction engine on the real tables (reservation, clock price, partial fills, expiry, cancel, ledger chain, invariants),
the simulated-market loader, the market-intelligence service, and the web/API access rules."""
import json
import sqlite3
from datetime import timedelta

import pytest

import simulate_market as SM
from app.db import connect
from tests.walletfx import set_balance
from app.services import auction as AS
from app.services import ledger, market_ai
from app.services.integrity import check_invariants
from app.services.trading import TradeError
from tests.conftest import login

T0 = AS.utcnow().replace(microsecond=0)


@pytest.fixture
def mk(db_path, make_user):
    conn = connect(db_path)
    conn.execute("DELETE FROM Credit_Listing")
    conn.execute("DELETE FROM Credit_Bid")
    conn.execute("DELETE FROM Credit_Auction")
    conn.execute("UPDATE Credit_Wallet SET reserved_credit = 0")
    ids = [r[0] for r in conn.execute("SELECT est_id FROM Credit_Wallet ORDER BY est_id LIMIT 3")]
    conn.commit()
    set_balance(conn, ids, 100)
    make_user("alice", est_id=ids[0])
    make_user("bob", est_id=ids[1])
    yield conn, ids
    conn.close()


def wallet(conn, e):
    r = conn.execute("SELECT available_credit a, reserved_credit r FROM Credit_Wallet WHERE est_id = ?", (e,)).fetchone()
    return r["a"], r["r"]


def test_create_reserves_credits_and_price_follows_the_clock(mk):
    conn, (a, b, _) = mk
    r = AS.create_auction(conn, a, 40, 50.0, 30.0, 10, now=T0)
    assert wallet(conn, a) == (100, 40) and not check_invariants(conn)
    row = conn.execute("SELECT * FROM Credit_Auction WHERE auction_id = ?", (r["id"],)).fetchone()
    assert AS.price_now(row, T0) == 50.0 and AS.price_now(row, T0 + timedelta(hours=5)) == 40.0
    assert AS.price_now(row, T0 + timedelta(hours=50)) == 30.0
    assert AS.ends_at(row) == T0 + timedelta(hours=10)


def test_creation_validation(mk):
    conn, (a, _, _) = mk
    for args in ((101, 50, 30, 10), (10, 30, 50, 10), (0, 50, 30, 10), (-5, 50, 30, 10), (10, 50, 30, 0), (10, 50, 30, 10 ** 6),
                 (float("nan"), 50, 30, 10), (10, 50, -1, 10)):
        with pytest.raises(TradeError):
            AS.create_auction(conn, a, *args, now=T0)
    assert wallet(conn, a) == (100, 0) and conn.execute("SELECT COUNT(*) FROM Credit_Auction").fetchone()[0] == 0


def test_partial_fills_at_the_price_on_the_clock_then_sold(mk):
    conn, (a, b, c) = mk
    aid = AS.create_auction(conn, a, 10, 50.0, 30.0, 10, now=T0)["id"]
    r1 = AS.buy_auction(conn, aid, b, 4, now=T0 + timedelta(hours=5))          # price 40
    assert r1["price"] == 40.0 and r1["remaining"] == 6 and r1["total"] == 160.0
    r2 = AS.buy_auction(conn, aid, c, 6, now=T0 + timedelta(hours=6))          # price 38
    assert r2["price"] == 38.0 and r2["remaining"] == 0
    assert conn.execute("SELECT status FROM Credit_Auction WHERE auction_id = ?", (aid,)).fetchone()[0] == "Sold"
    assert wallet(conn, a) == (90, 0) and wallet(conn, b) == (104, 0) and wallet(conn, c) == (106, 0)
    assert not check_invariants(conn) and ledger.verify_chain(conn)["ok"]
    with pytest.raises(TradeError):
        AS.buy_auction(conn, aid, b, 1, now=T0 + timedelta(hours=7))


def test_buy_rules(mk):
    conn, (a, b, _) = mk
    aid = AS.create_auction(conn, a, 10, 50.0, 30.0, 10, now=T0)["id"]
    n0 = conn.execute("SELECT COUNT(*) FROM Credit_Transaction").fetchone()[0]
    for who, q, when, code in ((a, 1, 1, 400), (b, 11, 1, 400), (b, 0, 1, 400), (b, -1, 1, 400), (b, 1, 11, 400)):
        with pytest.raises(TradeError) as e:
            AS.buy_auction(conn, aid, who, q, now=T0 + timedelta(hours=when))
        assert e.value.status == code
    with pytest.raises(TradeError) as e:
        AS.buy_auction(conn, 9999, b, 1, now=T0)
    assert e.value.status == 404
    assert wallet(conn, a) == (100, 10) and conn.execute("SELECT COUNT(*) FROM Credit_Transaction").fetchone()[0] == n0


def test_a_failed_purchase_changes_nothing(mk):
    conn, (a, b, _) = mk
    aid = AS.create_auction(conn, a, 10, 50.0, 30.0, 10, now=T0)["id"]
    before = [tuple(r) for r in conn.execute("SELECT * FROM Credit_Wallet ORDER BY est_id")]
    with pytest.raises(TradeError):
        AS.buy_auction(conn, aid, 987654, 5, now=T0 + timedelta(hours=1))      # buyer wallet missing -> the whole thing rolls back
    after = [tuple(r) for r in conn.execute("SELECT * FROM Credit_Wallet ORDER BY est_id")]
    assert [x[:3] for x in before] == [x[:3] for x in after]
    assert conn.execute("SELECT remaining_credit FROM Credit_Auction WHERE auction_id = ?", (aid,)).fetchone()[0] == 10
    assert ledger.verify_chain(conn)["ok"]


def test_expiry_releases_unsold_credits_and_hides_the_auction(mk):
    conn, (a, b, _) = mk
    aid = AS.create_auction(conn, a, 10, 50.0, 30.0, 2, now=T0)["id"]
    AS.buy_auction(conn, aid, b, 3, now=T0 + timedelta(hours=1))
    assert len(AS.active_auctions(conn, now=T0 + timedelta(hours=1))) == 1
    assert AS.active_auctions(conn, now=T0 + timedelta(hours=3)) == []
    assert AS.expire_due(conn, now=T0 + timedelta(hours=1)) == 0
    assert AS.expire_due(conn, now=T0 + timedelta(hours=3)) == 1 and AS.expire_due(conn, now=T0 + timedelta(hours=4)) == 0
    assert wallet(conn, a)[1] == 0 and not check_invariants(conn)
    assert conn.execute("SELECT status FROM Credit_Auction").fetchone()[0] == "Expired"


def test_cancel_permissions_and_release(mk):
    conn, (a, b, _) = mk
    aid = AS.create_auction(conn, a, 10, 50.0, 30.0, 5, now=T0)["id"]
    with pytest.raises(TradeError) as e:
        AS.cancel_auction(conn, aid, b)
    assert e.value.status == 403
    assert AS.cancel_auction(conn, aid, b, is_admin=True)["released"] == 10     # an admin may cancel
    assert wallet(conn, a) == (100, 0)
    with pytest.raises(TradeError):
        AS.cancel_auction(conn, aid, a)
    with pytest.raises(TradeError) as e:
        AS.cancel_auction(conn, 4242, a)
    assert e.value.status == 404


def test_two_auctions_cannot_double_reserve_the_same_credits(mk):
    conn, (a, _, _) = mk
    AS.create_auction(conn, a, 70, 50.0, 30.0, 5, now=T0)
    with pytest.raises(TradeError):
        AS.create_auction(conn, a, 40, 50.0, 30.0, 5, now=T0)
    AS.create_auction(conn, a, 30, 50.0, 30.0, 5, now=T0)
    assert wallet(conn, a) == (100, 100) and not check_invariants(conn)


# ---------------------------------------------------------------------------------------------------- web
def test_auction_web_flow_and_access(app, mk, db_path):         # `app` first: creating it may repair wallets from the ledger
    conn, (a, b, _) = mk
    alice, bob = app.test_client(), app.test_client()
    login(alice, "alice")
    login(bob, "bob")
    anon = app.test_client()
    assert anon.get("/market-intel").status_code == 302
    assert anon.post("/auction/create", data={}).status_code == 302
    r = alice.post("/auction/create", data={"credit_amount": "20", "start_price": "50", "reserve_price": "30", "duration_hours": "24"})
    assert r.status_code == 302
    aid = conn.execute("SELECT auction_id FROM Credit_Auction").fetchone()[0]
    assert alice.post("/auction/create", data={"seller_est_id": b, "credit_amount": "1", "start_price": "5", "reserve_price": "1", "duration_hours": "1"}).status_code == 302
    assert conn.execute("SELECT COUNT(*) FROM Credit_Auction WHERE seller_est_id = ?", (b,)).fetchone()[0] == 0   # company cannot act for another firm
    assert alice.post("/auction/create", data={"credit_amount": "abc", "start_price": "5", "reserve_price": "1", "duration_hours": "1"}).status_code == 400
    assert bob.post("/auction/cancel", data={"auction_id": aid}).status_code == 403
    assert bob.post("/auction/buy", data={"auction_id": aid, "quantity": "5"}).status_code == 302
    assert conn.execute("SELECT remaining_credit FROM Credit_Auction WHERE auction_id = ?", (aid,)).fetchone()[0] == 15
    page = bob.get("/market-intel")
    assert page.status_code == 200 and "Dutch auctions" in page.get_data(as_text=True)
    assert alice.post("/auction/cancel", data={"auction_id": aid}).status_code == 302
    assert not check_invariants(conn)
    assert bob.get("/market-intel?quantity=-5").status_code == 400
    assert bob.get("/market-intel?days=9999").status_code == 400
    assert bob.get("/market-intel/lab").status_code == 403


def test_csrf_is_enforced_on_auction_forms(db_path, make_user):
    from app import create_app
    app = create_app({"DATABASE": db_path, "TESTING": True, "CSRF_ENABLED": True})
    conn = connect(db_path)
    e = conn.execute("SELECT est_id FROM Credit_Wallet ORDER BY est_id LIMIT 1").fetchone()[0]
    conn.close()
    make_user("carol", est_id=e)
    c = app.test_client()
    c.post("/login", data={"username": "carol", "password": "password123"})
    assert c.post("/auction/create", data={"credit_amount": "1", "start_price": "5", "reserve_price": "1", "duration_hours": "1"}).status_code in (400, 403)


# ---------------------------------------------------------------------------------- simulated market loader
@pytest.fixture(scope="module")
def mkt_db(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("mkt") / "m.db")
    SM.build(path, days=420, seed=1, force=True, admin_password="admin-pass-123")
    return path


def test_loader_creates_a_consistent_ledgered_market(mkt_db):
    c = connect(mkt_db)
    n = c.execute("SELECT COUNT(*) FROM Credit_Transaction").fetchone()[0]
    assert n > 1500 and c.execute("SELECT COUNT(*) FROM Trade_Block").fetchone()[0] == n
    assert ledger.verify_chain(c)["ok"] and not check_invariants(c)
    assert c.execute("SELECT MIN(available_credit) FROM Credit_Wallet").fetchone()[0] >= 0
    assert c.execute("SELECT COUNT(*) FROM Establishment WHERE est_name LIKE 'Sim Trader%'").fetchone()[0] == 24
    assert c.execute("SELECT MAX(DATE(created_at)) FROM Credit_Transaction").fetchone()[0] is not None


def test_wallets_equal_opening_plus_net_flow_and_survive_startup_repair(mkt_db):
    from app import create_app
    create_app({"DATABASE": mkt_db, "TESTING": True})                          # startup recomputes wallets from the ledger
    c = connect(mkt_db)
    for e, avail in c.execute("SELECT est_id, available_credit FROM Credit_Wallet w JOIN Establishment USING (est_id) WHERE est_name LIKE 'Sim Trader%'"):
        net = c.execute("SELECT COALESCE(SUM(CASE WHEN buyer_est_id = ? THEN credit_amount ELSE 0 END) - SUM(CASE WHEN seller_est_id = ? THEN credit_amount ELSE 0 END), 0)"
                        " FROM Credit_Transaction", (e, e)).fetchone()[0]
        assert avail - net >= 499.9                                           # opening balance never below the buffer


def test_service_overview_on_a_simulated_market(mkt_db):
    c = connect(mkt_db)
    est = c.execute("SELECT est_id FROM Establishment WHERE est_name = 'Sim Trader 01'").fetchone()[0]
    o = market_ai.overview(c, est, 50, 20)
    assert o["available"] and o["forecast"]["available"] and o["recommendation"]["action"] in ("buy_now", "instalments", "wait")
    assert o["portfolio"]["available"] and o["portfolio"]["opening_qty"] >= 499.9
    assert o["demand"]["likely_biased"] is True
    assert o["anomalies"]["items"] and "not proof" in o["anomalies"]["note"]
    json.dumps(o, allow_nan=False)                                             # strict JSON


def test_service_declines_without_enough_data(tmp_path):
    import seed
    p = str(tmp_path / "empty.db")
    seed.build(p, demo=False, admin_user="admin", admin_password="admin-pass-123")
    c = connect(p)
    o = market_ai.overview(c, None)
    assert o["available"] is False


def test_daily_series_keeps_empty_days_and_vwap():
    import pandas as pd
    import datetime as dt
    t = pd.DataFrame({"trade_id": [1, 2, 3], "day": [0, 0, 3], "seller": 1, "buyer": 2, "qty": [1.0, 3.0, 2.0], "price": [10.0, 20.0, 30.0],
                      "date": [dt.date(2026, 1, 1)] * 2 + [dt.date(2026, 1, 4)]})
    d = market_ai.daily_from_tape(t)
    assert d.vwap.tolist()[0] == pytest.approx(17.5) and d.vwap.isna().tolist() == [False, True, True, False] and d.n_trades.tolist() == [2, 0, 0, 1]
    assert str(d.date.iloc[3]) == "2026-01-04"


def test_lab_is_deterministic_and_json_safe():
    a = market_ai.lab(seed=0, days=720, refresh=True)
    b = market_ai.lab(seed=0, days=720)
    assert a is b
    json.dumps(a, allow_nan=False)
    assert abs(a["elasticity"]["2sls"]["elasticity"] - a["elasticity"]["true"]) < abs(a["elasticity"]["ols"]["elasticity"] - a["elasticity"]["true"])
    assert a["anomaly"]["ensemble"]["auc"] > 0.9


def test_api_market_endpoints(mkt_db):
    from app import create_app
    app = create_app({"DATABASE": mkt_db, "TESTING": True, "CSRF_ENABLED": False})
    conn = connect(mkt_db)
    from app.auth import create_user
    est = conn.execute("SELECT est_id FROM Establishment WHERE est_name = 'Sim Trader 02'").fetchone()[0]
    create_user(conn, "trader", "password123", role="company", est_id=est)
    create_user(conn, "boss", "password123", role="admin")
    conn.commit()
    conn.close()
    anon = app.test_client()
    assert anon.get("/api/v1/market-intel").status_code == 401
    t = app.test_client()
    login(t, "trader")
    r = t.get("/api/v1/market-intel?quantity=10&days=15")
    assert r.status_code == 200 and r.get_json()["portfolio"]["available"]
    assert t.get("/api/v1/market-intel?quantity=-1").status_code == 400
    assert t.get("/api/v1/market-intel?side=swap").status_code == 400
    assert t.get("/api/v1/market-intel/lab").status_code == 403
    a = app.test_client()
    login(a, "boss")
    assert a.get("/api/v1/market-intel/lab").status_code == 200
    r = t.get("/api/v1/auctions")
    assert r.status_code == 200 and isinstance(r.get_json()["auctions"], list)


def test_portfolio_opening_balance_matches_what_was_loaded_and_the_tape_is_in_time_order(mkt_db):
    c = connect(mkt_db)
    est = c.execute("SELECT est_id FROM Establishment WHERE est_name = 'Sim Trader 03'").fetchone()[0]
    tape = market_ai.load_tape(c)
    assert tape.day.is_monotonic_increasing and tape.day.iloc[0] == 0 and list(tape.date) == sorted(tape.date)
    daily = market_ai.daily_from_tape(tape)
    p = market_ai.portfolio(c, est, tape, daily)
    wallet = c.execute("SELECT available_credit FROM Credit_Wallet WHERE est_id = ?", (est,)).fetchone()[0]
    net = c.execute("SELECT COALESCE(SUM(CASE WHEN buyer_est_id = ? THEN credit_amount ELSE 0 END) - SUM(CASE WHEN seller_est_id = ? THEN credit_amount ELSE 0 END), 0)"
                    " FROM Credit_Transaction", (est, est)).fetchone()[0]
    assert p["opening_qty"] == pytest.approx(wallet - net, abs=1e-3)           # the tape's net flow explains the closing balance
    issued = c.execute("SELECT COALESCE(SUM(quantity), 0) FROM Credit_Batch WHERE est_id = ? AND source = 'simulated'", (est,)).fetchone()[0]
    assert issued == wallet and c.execute("SELECT generated_credit FROM Credit_Wallet WHERE est_id = ?", (est,)).fetchone()[0] == issued
    assert p["position"] == pytest.approx(wallet, abs=1e-3)                   # FIFO lots reconcile to the wallet


def test_combined_database_has_plants_and_market_and_stays_consistent(tmp_path):
    import simulate_all as SA
    from app import create_app
    p = str(tmp_path / "full.db")
    s = SA.build(p, plants=30, months=36, days=300, seed=2, force=True, admin_password="admin-pass-123")
    assert s["trades"] > 500
    create_app({"DATABASE": p, "TESTING": True})                               # startup repairs must leave both worlds intact
    c = connect(p)
    assert c.execute("SELECT COUNT(*) FROM Ops_Period").fetchone()[0] > 0
    assert c.execute("SELECT COUNT(*) FROM Establishment WHERE est_name LIKE 'Sim Trader%'").fetchone()[0] == 24
    assert ledger.verify_chain(c)["ok"] and not check_invariants(c)
    assert market_ai.overview(c, None)["available"]


def test_combined_database_can_include_the_original_demo_data(tmp_path):
    import simulate_all as SA
    from app import create_app
    p = str(tmp_path / "all.db")
    SA.build(p, plants=30, months=36, days=300, seed=2, force=True, admin_password="admin-pass-123", demo=True)
    create_app({"DATABASE": p, "TESTING": True})
    c = connect(p)
    assert c.execute("SELECT COUNT(*) FROM Establishment WHERE est_name = 'ABC Steel Plant'").fetchone()[0] == 1
    assert c.execute("SELECT COUNT(*) FROM Activity_Data").fetchone()[0] > 0
    assert c.execute("SELECT COUNT(*) FROM Ops_Period").fetchone()[0] > 0 and c.execute("SELECT COUNT(*) FROM Establishment WHERE est_name LIKE 'Sim Trader%'").fetchone()[0] == 24
    assert ledger.verify_chain(c)["ok"] and not check_invariants(c)
    assert market_ai.overview(c, None)["available"]
