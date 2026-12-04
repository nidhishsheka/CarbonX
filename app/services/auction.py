"""Dutch auctions on the platform: reserve credits, run a descending clock, settle through the same atomic trading engine.

  create_auction   reserves the seller's credits (exactly like a listing) and starts the clock
  price_now        the clock price at a given instant (pure; the database stores only start, reserve, duration)
  buy_auction      a buyer takes some or all of the remaining credits at the CURRENT clock price; settlement, wallet moves, ledger
                   block and market history all go through trading._transfer inside one BEGIN IMMEDIATE transaction
  expire_due       auctions whose clock has run out release their unsold credits back to the seller
  cancel_auction   the seller (or an admin) withdraws an auction early

`now` is always passed in (a datetime in UTC), so behaviour is deterministic and testable; the web layer passes utcnow().
Time only moves the price DOWN, so a buyer who looked at a price a moment ago can only get it cheaper by the time the order lands.
"""
from datetime import datetime, timedelta, timezone

from ..market import auction as clock
from . import trading
from ..platform import events
from .market import update_market_history
from .trading import MIN_QTY, TradeError, _HALF, _expect_one, _number, _r, atomic

FMT = "%Y-%m-%d %H:%M:%S"
MAX_DURATION_HOURS = 24 * 30
PRICE_DECIMALS = 4


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)


def _fmt(dtm):
    return dtm.strftime(FMT)


def _parse(s):
    return datetime.strptime(s, FMT)


def price_now(row, now):
    """Clock price for an auction row (sqlite Row or dict) at `now`; the price at/after the end is the reserve."""
    elapsed = (now - _parse(row["start_time"])).total_seconds() / 3600.0
    return round(clock.price_at(row["start_price"], row["reserve_price"], row["duration_hours"], max(0.0, elapsed)), PRICE_DECIMALS)


def ends_at(row):
    return _parse(row["start_time"]) + timedelta(hours=row["duration_hours"])


def create_auction(conn, seller_est_id, credit_amount, start_price, reserve_price, duration_hours, now=None):
    now = now or utcnow()
    trading._require_may_sell(conn, seller_est_id)
    qty = _r(_number(credit_amount, "credit amount"))
    start = _r(_number(start_price, "start price"))
    reserve = _r(_number(reserve_price, "reserve price", allow_zero=True))
    hours = _number(duration_hours, "duration")
    if qty < MIN_QTY:
        raise TradeError("Invalid credit amount")
    trading._whole(qty)
    if reserve > start:
        raise TradeError("The reserve price cannot be above the start price")
    if hours > MAX_DURATION_HOURS:
        raise TradeError(f"Duration cannot exceed {MAX_DURATION_HOURS} hours")
    with atomic(conn):
        res = conn.execute(
            """UPDATE Credit_Wallet SET reserved_credit = reserved_credit + ?, updated_at = CURRENT_TIMESTAMP
               WHERE est_id = ? AND available_credit - reserved_credit >= ?""", (qty, seller_est_id, qty - _HALF))
        if res.rowcount != 1:
            if not conn.execute("SELECT 1 FROM Credit_Wallet WHERE est_id = ?", (seller_est_id,)).fetchone():
                raise TradeError("Seller wallet not found", 404)
            raise TradeError("Insufficient unreserved credits")
        aid = conn.execute(
            """INSERT INTO Credit_Auction (seller_est_id, credit_amount, remaining_credit, start_price, reserve_price, start_time, duration_hours)
               VALUES (?, ?, ?, ?, ?, ?, ?)""", (seller_est_id, qty, qty, start, reserve, _fmt(now), hours)).lastrowid
        events.emit(conn, "auction.created", {"auction_id": aid, "seller_est_id": seller_est_id, "credits": qty, "start_price": start, "reserve_price": reserve})
    return {"id": aid, "ends_at": _fmt(now + timedelta(hours=hours))}


def _release(conn, row, status):
    _expect_one(conn.execute("UPDATE Credit_Auction SET status = ? WHERE auction_id = ? AND status = 'Active'", (status, row["auction_id"])),
                "This auction is no longer active")
    if row["remaining_credit"] > _HALF:
        _expect_one(conn.execute(
            """UPDATE Credit_Wallet SET reserved_credit = MAX(reserved_credit - ?, 0), updated_at = CURRENT_TIMESTAMP
               WHERE est_id = ? AND reserved_credit >= ?""",
            (row["remaining_credit"], row["seller_est_id"], row["remaining_credit"] - _HALF)),
            "Seller's reserved credits are inconsistent; release aborted")


def buy_auction(conn, auction_id, buyer_est_id, quantity, now=None):
    now = now or utcnow()
    qty = _r(_number(quantity, "quantity"))
    if qty < MIN_QTY:
        raise TradeError("Invalid quantity")
    trading._whole(qty)
    with atomic(conn):
        row = conn.execute("SELECT * FROM Credit_Auction WHERE auction_id = ?", (auction_id,)).fetchone()
        if row is None:
            raise TradeError("Auction not found", 404)
        if row["status"] != "Active":
            raise TradeError("This auction is no longer active")
        if now >= ends_at(row):
            raise TradeError("This auction has ended")
        if qty > row["remaining_credit"] + _HALF:
            raise TradeError("Not enough credits left in this auction")
        if buyer_est_id == row["seller_est_id"]:
            raise TradeError("Seller cannot buy their own auction")
        price = price_now(row, now)
        left = _r(row["remaining_credit"] - qty)
        _expect_one(conn.execute(
            """UPDATE Credit_Auction SET remaining_credit = ?, status = CASE WHEN ? <= 0 THEN 'Sold' ELSE 'Active' END
               WHERE auction_id = ? AND status = 'Active' AND remaining_credit >= ?""",
            (max(left, 0.0), left, auction_id, qty - _HALF)), "This auction is no longer available")
        tid = trading._transfer(conn, row["seller_est_id"], buyer_est_id, qty, price, from_reservation=True)
        update_market_history(conn)
    return {"transaction_id": tid, "filled": qty, "price": price, "total": round(qty * price, 4), "remaining": max(left, 0.0)}


def expire_due(conn, now=None):
    """Close every Active auction whose clock has run out; unsold credits are released. -> number closed."""
    now = now or utcnow()
    closed = 0
    with atomic(conn):
        for row in conn.execute("SELECT * FROM Credit_Auction WHERE status = 'Active'").fetchall():
            if now >= ends_at(row):
                _release(conn, row, "Expired")
                closed += 1
    return closed


def cancel_auction(conn, auction_id, acting_est_id, is_admin=False):
    with atomic(conn):
        row = conn.execute("SELECT * FROM Credit_Auction WHERE auction_id = ?", (auction_id,)).fetchone()
        if row is None:
            raise TradeError("Auction not found", 404)
        if not is_admin and row["seller_est_id"] != acting_est_id:
            raise TradeError("You can only cancel your own auctions", 403)
        if row["status"] != "Active":
            raise TradeError("This auction is no longer active")
        _release(conn, row, "Cancelled")
    return {"released": _r(row["remaining_credit"])}


def active_auctions(conn, now=None):
    now = now or utcnow()
    out = []
    for r in conn.execute(
            """SELECT a.*, e.est_name FROM Credit_Auction a JOIN Establishment e ON e.est_id = a.seller_est_id
               WHERE a.status = 'Active' AND a.remaining_credit > 0 ORDER BY a.auction_id DESC""").fetchall():
        d = dict(r)
        end = ends_at(r)
        if now >= end:
            continue
        d["price_now"] = price_now(r, now)
        d["ends_at"] = _fmt(end)
        d["minutes_left"] = round((end - now).total_seconds() / 60.0, 1)
        out.append(d)
    return out
