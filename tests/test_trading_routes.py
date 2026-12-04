import sqlite3
from app import dialect

import pytest

from app import create_app
from app.db import connect
from tests.walletfx import set_balance
from app.services.integrity import check_invariants
from tests.conftest import login


@pytest.fixture
def market(app, db_path, make_user):
    conn = connect(db_path)
    conn.execute("DELETE FROM Credit_Listing")
    conn.execute("DELETE FROM Credit_Bid")
    conn.execute("UPDATE Credit_Wallet SET reserved_credit = 0")
    ids = [r[0] for r in conn.execute("SELECT est_id FROM Credit_Wallet ORDER BY est_id LIMIT 3")]
    conn.commit()
    set_balance(conn, ids, 50)
    conn.close()
    make_user("alice", est_id=ids[0])
    make_user("bob", est_id=ids[1])
    return {"path": db_path, "a": ids[0], "b": ids[1], "c": ids[2], "app": app}


def client_for(app, name):
    c = app.test_client()
    login(c, name)
    return c


def q(path, sql, *args):
    conn = dialect.connect(path)
    try:
        return conn.execute(sql, args).fetchall()
    finally:
        conn.close()


def test_listing_then_bid_trade_end_to_end_with_flash(market):
    app = market["app"]
    alice, bob = client_for(app, "alice"), client_for(app, "bob")
    assert alice.post("/create-listing", data={"credit_amount": 10, "price_per_credit": 5}).status_code == 302

    r = bob.post("/place-bid", data={"credit_amount": 4, "max_price": 6}, follow_redirects=True)
    assert r.status_code == 200
    assert "Bid placed: 4 credits traded immediately" in r.get_data(as_text=True)
    assert q(market["path"], "SELECT available_credit FROM Credit_Wallet WHERE est_id=?", market["b"])[0][0] == 54
    conn = connect(market["path"]); assert check_invariants(conn) == []; conn.close()


def test_forged_ids_are_ignored_on_new_routes(market):
    app = market["app"]
    alice = client_for(app, "alice")
    alice.post("/place-bid", data={"buyer_est_id": market["c"], "credit_amount": 1, "max_price": 1})
    assert q(market["path"], "SELECT buyer_est_id FROM Credit_Bid")[0][0] == market["a"]


def test_only_owner_can_cancel(market):
    app = market["app"]
    alice, bob = client_for(app, "alice"), client_for(app, "bob")
    alice.post("/create-listing", data={"credit_amount": 5, "price_per_credit": 5})
    lid = q(market["path"], "SELECT listing_id FROM Credit_Listing")[0][0]
    assert bob.post("/cancel-listing", data={"listing_id": lid}).status_code == 403
    assert alice.post("/cancel-listing", data={"listing_id": lid}).status_code == 302
    assert q(market["path"], "SELECT reserved_credit FROM Credit_Wallet WHERE est_id=?", market["a"])[0][0] == 0

    alice.post("/place-bid", data={"credit_amount": 1, "max_price": 1})
    bid = q(market["path"], "SELECT bid_id FROM Credit_Bid")[0][0]
    assert bob.post("/cancel-bid", data={"bid_id": bid}).status_code == 403
    assert alice.post("/cancel-bid", data={"bid_id": bid}).status_code == 302


@pytest.mark.parametrize("bad", ["abc", "nan", "inf", "-5", "0", ""])
def test_bad_numbers_give_400_not_500(market, bad):
    alice = client_for(market["app"], "alice")
    assert alice.post("/create-listing", data={"credit_amount": bad, "price_per_credit": 5}).status_code == 400
    assert alice.post("/place-bid", data={"credit_amount": bad, "max_price": 1}).status_code == 400
    assert alice.post("/buy-credit", data={"listing_id": 1, "quantity": bad}).status_code == 400


def test_trade_page_shows_book_and_only_owners_get_cancel_buttons(market):
    app = market["app"]
    alice, bob = client_for(app, "alice"), client_for(app, "bob")
    alice.post("/create-listing", data={"credit_amount": 5, "price_per_credit": 8})
    bob.post("/place-bid", data={"credit_amount": 2, "max_price": 3})
    page_a = alice.get("/trade").get_data(as_text=True)
    page_b = bob.get("/trade").get_data(as_text=True)
    assert "Best bid:" in page_a and "₹3.00" in page_a and "₹8.00" in page_a and "Spread:" in page_a
    assert "Cancel listing" in page_a and "Cancel listing" not in page_b
    assert "Cancel bid" in page_b and "Cancel bid" not in page_a


def test_admin_direct_trade_goes_through_engine_and_respects_reservations(market, make_user):
    app = market["app"]
    alice = client_for(app, "alice")
    alice.post("/create-listing", data={"credit_amount": 45, "price_per_credit": 5})   # 5 free left
    admin = app.test_client(); login(admin, "admin", "admin-pass-123")
    bad = admin.post("/trade", data={"seller_est_id": market["a"], "buyer_est_id": market["b"],
                                     "credit_amount": 6, "price_per_credit": 1})
    assert bad.status_code == 400
    ok = admin.post("/trade", data={"seller_est_id": market["a"], "buyer_est_id": market["b"],
                                    "credit_amount": 5, "price_per_credit": 1})
    assert ok.status_code == 302


@pytest.mark.sqlite_only
def test_existing_step2_database_upgrades_in_place(tmp_path):
    """A DB from before step 3: has the settlement trigger, no Credit_Bid."""
    import seed
    path = str(tmp_path / "old.db")
    seed.build(path, demo=True, admin_password="x" * 12)
    conn = dialect.connect(path)
    conn.execute("DROP TABLE Credit_Bid")
    conn.execute("""CREATE TRIGGER settle_credit_transaction AFTER INSERT ON Credit_Transaction
                    BEGIN SELECT 1; END""")
    conn.commit(); conn.close()

    create_app({"DATABASE": path, "TESTING": True})
    conn = dialect.connect(path)
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
    assert "Credit_Bid" in names and "settle_credit_transaction" not in names
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    conn.close()
