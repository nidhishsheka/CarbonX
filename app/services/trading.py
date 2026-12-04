"""Trading engine: atomic order book (asks = listings, bids) + settlement.

Rules every public function follows:
  * It runs inside ONE `BEGIN IMMEDIATE` transaction (see `atomic`). The write lock is taken
    before any read, so a concurrent trader waits and then sees the true, committed state.
  * Every UPDATE that must change exactly one row is checked via `rowcount`; if not, the whole
    operation rolls back. Nothing is ever half-applied.
  * Credits are rounded to 6 decimals so float residue can't strand a listing at 1e-16.

Matching is price-time priority. A trade executes at the RESTING order's price:
  * incoming bid  -> trades against the cheapest asks (oldest first) at the ask price
  * incoming ask  -> trades against the highest bids (oldest first) at the bid price
An establishment never trades with itself (those orders simply rest).

Money is not modelled yet: a trade moves credits and records price/total; there is no cash
balance, so bids don't escrow anything.
"""
import math
from .. import dialect
from contextlib import contextmanager

from . import credits, ledger
from ..platform import events
from .market import update_market_history

QTY_DECIMALS = 6
MIN_QTY = 10 ** -QTY_DECIMALS
_HALF = MIN_QTY / 2          # tolerance when comparing rounded quantities
_MAX_FILLS = 10_000          # safety valve; each loop iteration strictly consumes an order


class TradeError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


# --------------------------------------------------------------------------- helpers
def _r(x):
    return round(float(x), QTY_DECIMALS)


def _number(value, label, allow_zero=False):
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise TradeError(f"Invalid {label}")
    if not math.isfinite(v) or v < 0 or (v == 0 and not allow_zero):
        raise TradeError(f"Invalid {label}")
    return v


def _whole(qty):
    """Credits are serial-numbered whole tonnes (1 unit = 1 tCO2e): fractions cannot be traded."""
    if qty != int(qty):
        raise TradeError("Credits trade in whole tonnes (1 unit = 1 tCO2e)")
    return qty


@contextmanager
def atomic(conn):
    """All-or-nothing unit of work that takes the write lock up front."""
    if conn.in_transaction:
        raise RuntimeError("atomic() must start on a connection with no open transaction")
    try:
        conn.begin_write("ledger")
    except dialect.OperationalError as e:       # lock not obtained within the connection timeout
        raise TradeError("The market is busy - please try again.", 503) from e
    try:
        yield
    except BaseException:
        conn.rollback()
        raise
    conn.commit()


def _expect_one(cursor, message, status=409):
    if cursor.rowcount != 1:
        raise TradeError(message, status)


# --------------------------------------------------------------------------- settlement
def _transfer(conn, seller, buyer, qty, price, from_reservation):
    """Move credits seller -> buyer and record the trade. Returns the transaction id."""
    qty = _r(qty)
    if from_reservation:
        _expect_one(conn.execute(
            """UPDATE Credit_Wallet
               SET reserved_credit = MAX(reserved_credit - ?, 0)
               WHERE est_id = ? AND reserved_credit >= ?""",
            (qty, seller, qty - _HALF)),
            "Seller's reserved credits are inconsistent; trade aborted")

    if not conn.execute("SELECT 1 FROM Credit_Wallet WHERE est_id = ?", (buyer,)).fetchone():
        raise TradeError("Buyer wallet not found", 404)

    tid = conn.execute(
        """INSERT INTO Credit_Transaction
           (seller_est_id, buyer_est_id, credit_amount, price_per_credit, total_amount)
           VALUES (?, ?, ?, ?, ?)""",
        (seller, buyer, qty, price, round(qty * price, 4)),
    ).lastrowid
    try:        # the serial-numbered credits move in the SAME transaction as the trade record; the wallet follows them
        credits.transfer(conn, seller, buyer, int(qty), "market", ref="trade:%d" % tid, nested=True)
    except credits.CreditError as e:
        raise TradeError("Insufficient credits in seller wallet" if "insufficient" in str(e) else str(e), 409) from e

    conn.execute(
        """INSERT INTO Credit_Ledger (est_id, change_amount, transaction_type, description)
           VALUES (?, ?, 'Credit Sale', ?)""",
        (seller, -qty, f"Credits sold in transaction {tid}"))
    conn.execute(
        """INSERT INTO Credit_Ledger (est_id, change_amount, transaction_type, description)
           VALUES (?, ?, 'Credit Purchase', ?)""",
        (buyer, qty, f"Credits purchased in transaction {tid}"))
    ledger.append_trade(conn, tid)        # same transaction: a trade and its block commit or roll back together
    events.emit(conn, "trade.executed", {"transaction_id": tid, "seller_est_id": seller, "buyer_est_id": buyer, "credits": qty, "price": price})
    return tid


def _consume_listing(conn, listing_id, qty):
    _expect_one(conn.execute(
        """UPDATE Credit_Listing
           SET remaining_credit = MAX(ROUND(remaining_credit - ?, 6), 0),
               status = CASE WHEN ROUND(remaining_credit - ?, 6) <= 0 THEN 'Sold' ELSE 'Active' END
           WHERE listing_id = ? AND status = 'Active' AND remaining_credit >= ?""",
        (qty, qty, listing_id, qty - _HALF)),
        "This listing is no longer available")


def _consume_bid(conn, bid_id, qty):
    _expect_one(conn.execute(
        """UPDATE Credit_Bid
           SET remaining_credit = MAX(ROUND(remaining_credit - ?, 6), 0),
               status = CASE WHEN ROUND(remaining_credit - ?, 6) <= 0 THEN 'Filled' ELSE 'Open' END
           WHERE bid_id = ? AND status = 'Open' AND remaining_credit >= ?""",
        (qty, qty, bid_id, qty - _HALF)),
        "This bid is no longer available")


# --------------------------------------------------------------------------- matching
def _match_bid(conn, bid_id, buyer, max_price):
    """Fill a bid against the cheapest compatible asks. Returns (credits_filled, trades)."""
    filled, trades = 0.0, 0
    for _ in range(_MAX_FILLS):
        remaining = conn.execute(
            "SELECT remaining_credit FROM Credit_Bid WHERE bid_id = ?", (bid_id,)).fetchone()[0]
        if remaining <= _HALF:
            break
        ask = conn.execute(
            """SELECT listing_id, seller_est_id, remaining_credit, price_per_credit
               FROM Credit_Listing
               WHERE status = 'Active' AND remaining_credit > ?
                 AND price_per_credit <= ? AND seller_est_id != ?
               ORDER BY price_per_credit ASC, listing_id ASC LIMIT 1""",
            (_HALF, max_price, buyer)).fetchone()
        if ask is None:
            break
        qty = _r(min(remaining, ask["remaining_credit"]))
        _consume_listing(conn, ask["listing_id"], qty)
        _consume_bid(conn, bid_id, qty)
        _transfer(conn, ask["seller_est_id"], buyer, qty, ask["price_per_credit"], from_reservation=True)
        filled += qty
        trades += 1
    return _r(filled), trades


def _match_listing(conn, listing_id, seller, min_price):
    """Fill a new ask against the highest compatible bids. Returns (credits_filled, trades)."""
    filled, trades = 0.0, 0
    for _ in range(_MAX_FILLS):
        remaining = conn.execute(
            "SELECT remaining_credit FROM Credit_Listing WHERE listing_id = ?", (listing_id,)).fetchone()[0]
        if remaining <= _HALF:
            break
        bid = conn.execute(
            """SELECT bid_id, buyer_est_id, remaining_credit, max_price
               FROM Credit_Bid
               WHERE status = 'Open' AND remaining_credit > ?
                 AND max_price >= ? AND buyer_est_id != ?
               ORDER BY max_price DESC, bid_id ASC LIMIT 1""",
            (_HALF, min_price, seller)).fetchone()
        if bid is None:
            break
        qty = _r(min(remaining, bid["remaining_credit"]))
        _consume_listing(conn, listing_id, qty)
        _consume_bid(conn, bid["bid_id"], qty)
        _transfer(conn, seller, bid["buyer_est_id"], qty, bid["max_price"], from_reservation=True)
        filled += qty
        trades += 1
    return _r(filled), trades


# --------------------------------------------------------------------------- public API
def sale_ban(conn, est_id):
    """The year of the oldest unsettled compliance penalty, or None. While one is open an establishment may buy but not offer credits for sale."""
    r = conn.execute("SELECT year FROM Compliance_Penalty WHERE est_id = ? AND (makegood_at IS NULL OR fee_paid_at IS NULL) ORDER BY year LIMIT 1", (est_id,)).fetchone()
    return r[0] if r else None


def _require_may_sell(conn, est_id):
    y = sale_ban(conn, est_id)
    if y is not None:
        raise TradeError(f"Selling is suspended: the {y} carbon-neutrality penalty is not settled yet. Surrender the missing credits and clear the fee on the Carbon neutrality page.", 403)


def create_listing(conn, seller_est_id, credit_amount, price_per_credit):
    """Reserve credits and post an ask; it may match resting bids immediately."""
    _require_may_sell(conn, seller_est_id)
    qty = _r(_number(credit_amount, "credit amount"))
    price = _r(_number(price_per_credit, "price"))
    if qty < MIN_QTY:
        raise TradeError("Invalid credit amount")
    _whole(qty)

    with atomic(conn):
        reserved = conn.execute(
            """UPDATE Credit_Wallet
               SET reserved_credit = reserved_credit + ?, updated_at = CURRENT_TIMESTAMP
               WHERE est_id = ? AND available_credit - reserved_credit >= ?""",
            (qty, seller_est_id, qty - _HALF))
        if reserved.rowcount != 1:
            exists = conn.execute(
                "SELECT 1 FROM Credit_Wallet WHERE est_id = ?", (seller_est_id,)).fetchone()
            if not exists:
                raise TradeError("Seller wallet not found", 404)
            raise TradeError("Insufficient unreserved credits")

        listing_id = conn.execute(
            """INSERT INTO Credit_Listing (seller_est_id, credit_amount, remaining_credit, price_per_credit)
               VALUES (?, ?, ?, ?)""",
            (seller_est_id, qty, qty, price)).lastrowid

        filled, trades = _match_listing(conn, listing_id, seller_est_id, price)
        update_market_history(conn)
    return {"id": listing_id, "filled": filled, "trades": trades, "remaining": _r(qty - filled)}


def place_bid(conn, buyer_est_id, credit_amount, max_price):
    """Post a bid; it fills against the cheapest asks now, and any remainder rests in the book."""
    qty = _r(_number(credit_amount, "credit amount"))
    price = _r(_number(max_price, "price", allow_zero=True))
    if qty < MIN_QTY:
        raise TradeError("Invalid credit amount")
    _whole(qty)

    with atomic(conn):
        if not conn.execute("SELECT 1 FROM Credit_Wallet WHERE est_id = ?", (buyer_est_id,)).fetchone():
            raise TradeError("Buyer wallet not found", 404)
        bid_id = conn.execute(
            """INSERT INTO Credit_Bid (buyer_est_id, credit_amount, remaining_credit, max_price)
               VALUES (?, ?, ?, ?)""",
            (buyer_est_id, qty, qty, price)).lastrowid

        filled, trades = _match_bid(conn, bid_id, buyer_est_id, price)
        update_market_history(conn)
    return {"id": bid_id, "filled": filled, "trades": trades, "remaining": _r(qty - filled)}


def buy_from_listing(conn, listing_id, buyer_est_id, quantity):
    """Take a specific listing (market order against one ask), at that listing's price."""
    qty = _r(_number(quantity, "quantity"))
    if qty < MIN_QTY:
        raise TradeError("Invalid quantity")
    _whole(qty)

    with atomic(conn):
        # Read INSIDE the write lock: this is the state we will actually modify.
        listing = conn.execute(
            """SELECT listing_id, seller_est_id, remaining_credit, price_per_credit, status
               FROM Credit_Listing WHERE listing_id = ?""", (listing_id,)).fetchone()
        if listing is None:
            raise TradeError("Listing not found", 404)
        if listing["status"] != "Active":
            raise TradeError("This listing is no longer active")
        if qty > listing["remaining_credit"] + _HALF:
            raise TradeError("Not enough credits available in this listing")
        if buyer_est_id == listing["seller_est_id"]:
            raise TradeError("Seller cannot buy their own listing")

        _consume_listing(conn, listing_id, qty)
        tid = _transfer(conn, listing["seller_est_id"], buyer_est_id, qty,
                        listing["price_per_credit"], from_reservation=True)
        update_market_history(conn)
    return {"transaction_id": tid, "filled": qty, "trades": 1}


def direct_trade(conn, seller_est_id, buyer_est_id, credit_amount, price_per_credit):
    """Admin ledger entry: moves UNRESERVED credits only (never credits backing a listing)."""
    qty = _r(_number(credit_amount, "credit amount"))
    price = _r(_number(price_per_credit, "price", allow_zero=True))
    if qty < MIN_QTY:
        raise TradeError("Invalid credit amount")
    _whole(qty)
    if seller_est_id == buyer_est_id:
        raise TradeError("Seller and buyer cannot be the same establishment.")

    with atomic(conn):
        wallet = conn.execute(
            "SELECT available_credit - reserved_credit AS free FROM Credit_Wallet WHERE est_id = ?",
            (seller_est_id,)).fetchone()
        if wallet is None:
            raise TradeError("Seller wallet not found", 404)
        if wallet["free"] < qty - _HALF:
            raise TradeError("Seller does not have enough unreserved credits")
        tid = _transfer(conn, seller_est_id, buyer_est_id, qty, price, from_reservation=False)
        update_market_history(conn)
    return {"transaction_id": tid, "filled": qty, "trades": 1}


def cancel_listing(conn, listing_id, acting_est_id, is_admin=False):
    """Withdraw the unsold part of a listing and release its reservation."""
    with atomic(conn):
        listing = conn.execute(
            "SELECT seller_est_id, remaining_credit, status FROM Credit_Listing WHERE listing_id = ?",
            (listing_id,)).fetchone()
        if listing is None:
            raise TradeError("Listing not found", 404)
        if not is_admin and listing["seller_est_id"] != acting_est_id:
            raise TradeError("You can only cancel your own listings", 403)
        if listing["status"] != "Active":
            raise TradeError("This listing is no longer active")

        _expect_one(conn.execute(
            "UPDATE Credit_Listing SET status = 'Cancelled' WHERE listing_id = ? AND status = 'Active'",
            (listing_id,)), "This listing is no longer active")
        _expect_one(conn.execute(
            """UPDATE Credit_Wallet
               SET reserved_credit = MAX(reserved_credit - ?, 0), updated_at = CURRENT_TIMESTAMP
               WHERE est_id = ? AND reserved_credit >= ?""",
            (listing["remaining_credit"], listing["seller_est_id"], listing["remaining_credit"] - _HALF)),
            "Seller's reserved credits are inconsistent; cancel aborted")
        update_market_history(conn)
    return {"released": _r(listing["remaining_credit"])}


def cancel_bid(conn, bid_id, acting_est_id, is_admin=False):
    with atomic(conn):
        bid = conn.execute(
            "SELECT buyer_est_id, remaining_credit, status FROM Credit_Bid WHERE bid_id = ?",
            (bid_id,)).fetchone()
        if bid is None:
            raise TradeError("Bid not found", 404)
        if not is_admin and bid["buyer_est_id"] != acting_est_id:
            raise TradeError("You can only cancel your own bids", 403)
        if bid["status"] != "Open":
            raise TradeError("This bid is no longer open")
        _expect_one(conn.execute(
            "UPDATE Credit_Bid SET status = 'Cancelled' WHERE bid_id = ? AND status = 'Open'",
            (bid_id,)), "This bid is no longer open")
        update_market_history(conn)
    return {"cancelled": _r(bid["remaining_credit"])}
