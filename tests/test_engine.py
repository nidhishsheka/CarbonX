import random
import sqlite3
import threading
from types import SimpleNamespace

import pytest

from app.db import connect
from tests.walletfx import set_balance
from app.services import trading as T
from app.services.integrity import check_invariants, total_credits
from app.services.trading import TradeError


@pytest.fixture
def book(app, db_path):
    """Clean market: no listings/bids, four establishments each holding 50 free credits."""
    conn = connect(db_path)
    conn.execute("DELETE FROM Credit_Listing")
    conn.execute("DELETE FROM Credit_Bid")
    conn.execute("UPDATE Credit_Wallet SET reserved_credit = 0")
    ids = [r[0] for r in conn.execute("SELECT est_id FROM Credit_Wallet ORDER BY est_id LIMIT 4")]
    conn.commit()
    set_balance(conn, ids, 50)
    assert check_invariants(conn) == [], "demo database should start consistent"
    yield SimpleNamespace(path=db_path, conn=conn, a=ids[0], b=ids[1], c=ids[2], d=ids[3])
    conn.close()


def wallet(conn, est):
    r = conn.execute("SELECT available_credit, reserved_credit FROM Credit_Wallet WHERE est_id=?", (est,)).fetchone()
    return round(r[0], 6), round(r[1], 6)


# ------------------------------------------------------------------ listings
def test_listing_reserves_credits(book):
    r = T.create_listing(book.conn, book.a, 10, 5.0)
    assert r["trades"] == 0 and r["remaining"] == 10
    assert wallet(book.conn, book.a) == (50, 10)
    assert check_invariants(book.conn) == []


def test_cannot_list_more_than_unreserved(book):
    T.create_listing(book.conn, book.a, 45, 5.0)
    with pytest.raises(TradeError, match="Insufficient unreserved"):
        T.create_listing(book.conn, book.a, 6, 5.0)
    assert wallet(book.conn, book.a) == (50, 45)          # failed attempt changed nothing


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), "abc", None])
def test_rejects_bad_quantities(book, bad):
    with pytest.raises(TradeError):
        T.create_listing(book.conn, book.a, bad, 5.0)
    with pytest.raises(TradeError):
        T.place_bid(book.conn, book.a, bad, 5.0)
    with pytest.raises(TradeError):
        T.buy_from_listing(book.conn, 1, book.a, bad)


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf")])
def test_rejects_bad_prices(book, bad):
    with pytest.raises(TradeError):
        T.create_listing(book.conn, book.a, 1, bad)


# ------------------------------------------------------------------ buying from a listing
def test_buy_partial_then_rest(book):
    lid = T.create_listing(book.conn, book.a, 10, 5.0)["id"]
    before = total_credits(book.conn)
    T.buy_from_listing(book.conn, lid, book.b, 4)
    assert wallet(book.conn, book.a) == (46, 6) and wallet(book.conn, book.b) == (54, 0)
    T.buy_from_listing(book.conn, lid, book.c, 6)
    row = book.conn.execute("SELECT status, remaining_credit FROM Credit_Listing WHERE listing_id=?", (lid,)).fetchone()
    assert tuple(row) == ("Sold", 0)
    assert wallet(book.conn, book.a) == (40, 0)
    assert total_credits(book.conn) == before             # trading never creates/destroys credits
    assert check_invariants(book.conn) == []


def test_buy_rules(book):
    lid = T.create_listing(book.conn, book.a, 5, 5.0)["id"]
    with pytest.raises(TradeError, match="own listing"):
        T.buy_from_listing(book.conn, lid, book.a, 1)
    with pytest.raises(TradeError, match="Not enough"):
        T.buy_from_listing(book.conn, lid, book.b, 6)
    with pytest.raises(TradeError) as e:
        T.buy_from_listing(book.conn, 999999, book.b, 1)
    assert e.value.status == 404
    T.buy_from_listing(book.conn, lid, book.b, 5)
    with pytest.raises(TradeError, match="no longer active"):
        T.buy_from_listing(book.conn, lid, book.c, 1)
    assert check_invariants(book.conn) == []


def test_failed_trade_leaves_no_partial_writes(book, monkeypatch):
    lid = T.create_listing(book.conn, book.a, 5, 5.0)["id"]
    snapshot = (wallet(book.conn, book.a), wallet(book.conn, book.b),
                book.conn.execute("SELECT COUNT(*) FROM Credit_Transaction").fetchone()[0])

    def boom(*a, **k):
        raise sqlite3.OperationalError("disk I/O error")
    monkeypatch.setattr(T, "update_market_history", boom)      # fails AFTER the wallets were moved
    with pytest.raises(sqlite3.OperationalError):
        T.buy_from_listing(book.conn, lid, book.b, 2)
    monkeypatch.undo()

    assert snapshot == (wallet(book.conn, book.a), wallet(book.conn, book.b),
                        book.conn.execute("SELECT COUNT(*) FROM Credit_Transaction").fetchone()[0])
    assert book.conn.execute("SELECT remaining_credit FROM Credit_Listing WHERE listing_id=?", (lid,)).fetchone()[0] == 5
    assert check_invariants(book.conn) == []


def test_credits_trade_in_whole_tonnes_only(book):
    """Credits are serial-numbered whole tonnes: a fraction is refused everywhere, and nothing is left half-done."""
    lid = T.create_listing(book.conn, book.a, 3, 5.0)["id"]
    before = wallet(book.conn, book.a)
    for call in (lambda: T.create_listing(book.conn, book.a, 0.3, 5.0), lambda: T.place_bid(book.conn, book.b, 1.5, 5.0),
                 lambda: T.buy_from_listing(book.conn, lid, book.b, 0.1), lambda: T.direct_trade(book.conn, book.a, book.b, 2.5, 1.0)):
        with pytest.raises(TradeError, match="whole tonnes"):
            call()
    assert wallet(book.conn, book.a) == before
    for _ in range(3):
        T.buy_from_listing(book.conn, lid, book.b, 1)
    assert book.conn.execute("SELECT status FROM Credit_Listing WHERE listing_id=?", (lid,)).fetchone()[0] == "Sold"
    assert check_invariants(book.conn) == []


# ------------------------------------------------------------------ order book matching
def test_bid_rests_when_nothing_crosses(book):
    T.create_listing(book.conn, book.a, 10, 8.0)
    r = T.place_bid(book.conn, book.b, 5, 7.0)
    assert r["trades"] == 0 and r["remaining"] == 5
    assert book.conn.execute("SELECT status FROM Credit_Bid WHERE bid_id=?", (r["id"],)).fetchone()[0] == "Open"


def test_incoming_bid_takes_cheapest_ask_first_at_ask_price(book):
    T.create_listing(book.conn, book.a, 5, 9.0)
    cheap = T.create_listing(book.conn, book.c, 5, 6.0)["id"]
    r = T.place_bid(book.conn, book.b, 7, 10.0)                # willing to pay up to 10
    assert r["filled"] == 7 and r["trades"] == 2
    trades = book.conn.execute(
        "SELECT seller_est_id, credit_amount, price_per_credit FROM Credit_Transaction ORDER BY transaction_id DESC LIMIT 2"
    ).fetchall()
    assert [tuple(t) for t in reversed(trades)] == [(book.c, 5.0, 6.0), (book.a, 2.0, 9.0)]   # cheapest first, at ASK prices
    assert book.conn.execute("SELECT status FROM Credit_Listing WHERE listing_id=?", (cheap,)).fetchone()[0] == "Sold"
    assert check_invariants(book.conn) == []


def test_time_priority_at_same_price(book):
    first = T.create_listing(book.conn, book.a, 5, 6.0)["id"]
    second = T.create_listing(book.conn, book.c, 5, 6.0)["id"]
    T.place_bid(book.conn, book.b, 5, 6.0)
    st = lambda i: book.conn.execute("SELECT status FROM Credit_Listing WHERE listing_id=?", (i,)).fetchone()[0]
    assert (st(first), st(second)) == ("Sold", "Active")


def test_partial_fill_leaves_bid_open(book):
    T.create_listing(book.conn, book.a, 3, 6.0)
    r = T.place_bid(book.conn, book.b, 10, 6.0)
    assert (r["filled"], r["remaining"]) == (3, 7)
    row = book.conn.execute("SELECT status, remaining_credit FROM Credit_Bid WHERE bid_id=?", (r["id"],)).fetchone()
    assert tuple(row) == ("Open", 7)


def test_incoming_ask_hits_best_bid_at_bid_price(book):
    T.place_bid(book.conn, book.b, 4, 7.0)
    T.place_bid(book.conn, book.c, 4, 9.0)                      # higher bid -> served first
    r = T.create_listing(book.conn, book.a, 6, 6.0)
    assert r["filled"] == 6 and r["trades"] == 2
    trades = book.conn.execute(
        "SELECT buyer_est_id, credit_amount, price_per_credit FROM Credit_Transaction ORDER BY transaction_id DESC LIMIT 2"
    ).fetchall()
    assert [tuple(t) for t in reversed(trades)] == [(book.c, 4.0, 9.0), (book.b, 2.0, 7.0)]  # at BID prices
    assert wallet(book.conn, book.a) == (44, 0)
    assert check_invariants(book.conn) == []


def test_no_self_trading(book):
    T.create_listing(book.conn, book.a, 5, 5.0)
    r = T.place_bid(book.conn, book.a, 5, 10.0)                 # would cross its own ask
    assert r["trades"] == 0
    r2 = T.create_listing(book.conn, book.a, 1, 1.0)            # would cross its own bid
    assert r2["trades"] == 0


def test_bid_below_ask_never_executes(book):
    T.create_listing(book.conn, book.a, 5, 8.0)
    assert T.place_bid(book.conn, book.b, 5, 7.99)["trades"] == 0


# ------------------------------------------------------------------ cancel / direct
def test_cancel_listing_releases_reservation_and_enforces_owner(book):
    lid = T.create_listing(book.conn, book.a, 10, 5.0)["id"]
    T.buy_from_listing(book.conn, lid, book.b, 3)
    with pytest.raises(TradeError) as e:
        T.cancel_listing(book.conn, lid, book.b)
    assert e.value.status == 403
    assert T.cancel_listing(book.conn, lid, book.a)["released"] == 7
    assert wallet(book.conn, book.a) == (47, 0)
    with pytest.raises(TradeError, match="no longer active"):
        T.cancel_listing(book.conn, lid, book.a)
    assert check_invariants(book.conn) == []
    assert T.create_listing(book.conn, book.a, 47, 5.0)       # freed credits are usable again


def test_admin_can_cancel_anyones_listing(book):
    lid = T.create_listing(book.conn, book.a, 10, 5.0)["id"]
    T.cancel_listing(book.conn, lid, acting_est_id=None, is_admin=True)
    assert wallet(book.conn, book.a) == (50, 0)


def test_cancel_bid(book):
    bid = T.place_bid(book.conn, book.b, 5, 1.0)["id"]
    with pytest.raises(TradeError) as e:
        T.cancel_bid(book.conn, bid, book.c)
    assert e.value.status == 403
    T.cancel_bid(book.conn, bid, book.b)
    assert T.create_listing(book.conn, book.a, 5, 0.5)["trades"] == 0      # cancelled bid is gone


def test_direct_trade_cannot_touch_reserved_credits(book):
    T.create_listing(book.conn, book.a, 40, 5.0)               # 10 free, 40 reserved
    with pytest.raises(TradeError, match="unreserved"):
        T.direct_trade(book.conn, book.a, book.b, 11, 3.0)
    T.direct_trade(book.conn, book.a, book.b, 10, 3.0)
    assert wallet(book.conn, book.a) == (40, 40)
    assert check_invariants(book.conn) == []


# ------------------------------------------------------------------ market history
def test_market_history_updates_on_every_trade_and_uses_utc_day(book):
    T.create_listing(book.conn, book.a, 10, 5.0)
    assert book.conn.execute("SELECT COUNT(*) FROM Market_History WHERE trade_date = DATE('now')").fetchone()[0] == 0
    lid = book.conn.execute("SELECT MAX(listing_id) FROM Credit_Listing").fetchone()[0]
    T.buy_from_listing(book.conn, lid, book.b, 2)
    row = book.conn.execute("SELECT credits_traded, active_listings FROM Market_History WHERE trade_date = DATE('now')").fetchone()
    assert row["credits_traded"] >= 2 and row["active_listings"] == 1
    T.place_bid(book.conn, book.c, 3, 5.0)                      # bid-path trade is recorded too
    row2 = book.conn.execute("SELECT credits_traded FROM Market_History WHERE trade_date = DATE('now')").fetchone()
    assert row2["credits_traded"] == row["credits_traded"] + 3


# ------------------------------------------------------------------ concurrency
class PauseBeforeWrite:
    """Connection wrapper: both threads finish their reads, then meet at a barrier right before
    their first write - the interleaving that oversold listings in the old code."""
    def __init__(self, conn, barrier):
        self._c, self._b = conn, barrier

    def execute(self, sql, *a):
        if sql.lstrip().upper().startswith(("INSERT INTO CREDIT_TRANSACTION", "UPDATE CREDIT_LISTING")):
            self._b.wait(timeout=5)
        return self._c.execute(sql, *a)

    def __getattr__(self, name):
        return getattr(self._c, name)


def _run_threads(targets):
    errors = []
    def wrap(fn):
        def inner():
            try:
                fn()
            except Exception as e:      # noqa: BLE001
                errors.append(e)
        return inner
    ts = [threading.Thread(target=wrap(t)) for t in targets]
    [t.start() for t in ts]
    [t.join(timeout=60) for t in ts]
    return errors


def test_two_buyers_cannot_both_buy_the_same_credits(book):
    """The exact bug reproduced before the fix: 2 buyers x 5 credits from a 5-credit listing."""
    T.create_listing(book.conn, book.a, 5, 10.0)
    lid = book.conn.execute("SELECT MAX(listing_id) FROM Credit_Listing").fetchone()[0]
    T.create_listing(book.conn, book.a, 5, 11.0)               # second listing keeps reserved > 5 (hid the bug before)
    before = total_credits(book.conn)
    outcomes = []

    def buyer(est):
        def run():
            conn = connect(book.path)
            try:
                T.buy_from_listing(conn, lid, est, 5)
                outcomes.append("ok")
            except TradeError as e:
                outcomes.append(f"rejected: {e}")
            finally:
                conn.close()
        return run

    assert _run_threads([buyer(book.b), buyer(book.c)]) == []
    assert sorted(o.split(":")[0] for o in outcomes) == ["ok", "rejected"]
    assert book.conn.execute(
        "SELECT COALESCE(SUM(credit_amount),0) FROM Credit_Transaction WHERE seller_est_id=? AND price_per_credit=10.0",
        (book.a,)).fetchone()[0] == 5
    assert wallet(book.conn, book.a) == (45, 5)                 # only the second listing is still reserved
    assert total_credits(book.conn) == before
    assert check_invariants(book.conn) == []


def test_many_threads_hammering_one_listing(book):
    T.create_listing(book.conn, book.a, 5, 4.0)
    lid = book.conn.execute("SELECT MAX(listing_id) FROM Credit_Listing").fetchone()[0]
    before = total_credits(book.conn)
    ok, rejected = [], []
    buyers = [book.b, book.c, book.d]

    def buy(i):
        def run():
            conn = connect(book.path)
            try:
                T.buy_from_listing(conn, lid, buyers[i % 3], 1)
                ok.append(1)
            except TradeError:
                rejected.append(1)
            finally:
                conn.close()
        return run

    assert _run_threads([buy(i) for i in range(16)]) == []
    assert len(ok) == 5 and len(rejected) == 11                 # exactly the 5 credits that existed
    assert total_credits(book.conn) == before
    assert check_invariants(book.conn) == []


def test_concurrent_bids_and_asks_keep_books_consistent(book):
    before = total_credits(book.conn)
    est = [book.a, book.b, book.c, book.d]

    def worker(seed):
        def run():
            rnd = random.Random(seed)
            conn = connect(book.path)
            try:
                for _ in range(15):
                    who = rnd.choice(est)
                    try:
                        if rnd.random() < 0.5:
                            T.create_listing(conn, who, round(rnd.uniform(0.1, 3), 2), round(rnd.uniform(4, 8), 2))
                        else:
                            T.place_bid(conn, who, round(rnd.uniform(0.1, 3), 2), round(rnd.uniform(4, 8), 2))
                    except TradeError:
                        pass
            finally:
                conn.close()
        return run

    assert _run_threads([worker(s) for s in range(6)]) == []
    assert total_credits(book.conn) == before
    assert check_invariants(book.conn) == []


# ------------------------------------------------------------------ randomized property test
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_random_operations_never_break_invariants(book, seed):
    rnd = random.Random(seed)
    est = [book.a, book.b, book.c, book.d]
    before = total_credits(book.conn)
    for step in range(120):
        who = rnd.choice(est)
        op = rnd.choice(["list", "bid", "buy", "cancel_l", "cancel_b", "direct"])
        try:
            if op == "list":
                T.create_listing(book.conn, who, round(rnd.uniform(0.01, 9), 2), round(rnd.uniform(1, 10), 2))
            elif op == "bid":
                T.place_bid(book.conn, who, round(rnd.uniform(0.01, 9), 2), round(rnd.uniform(1, 10), 2))
            elif op == "buy":
                rows = book.conn.execute("SELECT listing_id FROM Credit_Listing WHERE status='Active'").fetchall()
                if rows:
                    T.buy_from_listing(book.conn, rnd.choice(rows)[0], who, round(rnd.uniform(0.01, 5), 2))
            elif op == "cancel_l":
                rows = book.conn.execute("SELECT listing_id FROM Credit_Listing WHERE status='Active'").fetchall()
                if rows:
                    T.cancel_listing(book.conn, rnd.choice(rows)[0], None, is_admin=True)
            elif op == "cancel_b":
                rows = book.conn.execute("SELECT bid_id FROM Credit_Bid WHERE status='Open'").fetchall()
                if rows:
                    T.cancel_bid(book.conn, rnd.choice(rows)[0], None, is_admin=True)
            else:
                other = rnd.choice([e for e in est if e != who])
                T.direct_trade(book.conn, who, other, round(rnd.uniform(0.01, 4), 2), round(rnd.uniform(1, 10), 2))
        except TradeError:
            pass
        assert check_invariants(book.conn) == [], f"seed {seed} step {step} op {op}"
        assert total_credits(book.conn) == before
