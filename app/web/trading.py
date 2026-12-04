import math
from .. import dialect

from flask import (Blueprint, abort, current_app, flash, g, redirect,
                   render_template, request)

from ..auth import acting_est_id, admin_required, login_required
from ..db import get_db
from ..ml.forecast import get_price_prediction
from ..services import market as market_svc
from ..services import trading as trading_svc
from ..services.pricing import reference_price
from ..services.trading import TradeError

bp = Blueprint("trading", __name__)


def _form_float(name):
    try:
        v = float(request.form[name])
    except (KeyError, ValueError):
        abort(400, f"Invalid or missing '{name}'.")
    if not math.isfinite(v):
        abort(400, f"Invalid '{name}'.")
    return v


def _form_int(name):
    try:
        return int(request.form[name])
    except (KeyError, ValueError):
        abort(400, f"Invalid or missing '{name}'.")


def _run(conn, fn, *args, success):
    """Run an engine call (it commits/rolls back itself); flash a message and go back to /trade."""
    try:
        result = fn(conn, *args)
    except TradeError as e:
        return str(e), e.status
    except dialect.IntegrityError as e:
        return f"Transaction failed: {e}", 400
    flash(success(result), "success")
    return redirect("/trade")


def _fill_text(noun, r):
    if r["trades"]:
        return (f"{noun} placed: {r['filled']:g} credits traded immediately in {r['trades']} "
                f"trade(s); {r['remaining']:g} resting in the book.")
    return f"{noun} placed. No matching orders yet - it is resting in the book."


@bp.route("/trade", methods=["GET", "POST"])
@login_required
def trade():
    conn = get_db()
    try:
        if request.method == "POST":
            # Direct OTC ledger entry moves credits without the counterparty's consent -> admin only.
            if g.user["role"] != "admin":
                abort(403)
            return _run(
                conn, trading_svc.direct_trade,
                _form_int("seller_est_id"), _form_int("buyer_est_id"),
                _form_float("credit_amount"), _form_float("price_per_credit"),
                success=lambda r: "Direct trade recorded.",
            )
        ctx = market_svc.get_trade_page_data(conn)
        if g.user["role"] != "admin":  # forms only offer the user's own establishment
            ctx["establishments"] = [e for e in ctx["establishments"] if e["est_id"] == g.user["est_id"]]
        ctx["reference"] = reference_price(conn)
        ctx["my_est_id"] = g.user["est_id"]
        ctx["is_admin"] = g.user["role"] == "admin"
    finally:
        conn.close()

    ctx["prediction"] = get_price_prediction(current_app.config["DATABASE"])
    return render_template("trade.html", **ctx)


@bp.route("/market")
@login_required
def market():
    conn = get_db()
    try:
        trend = market_svc.get_market_trend(conn)
        market_data = conn.execute(
            "SELECT * FROM Market_History ORDER BY trade_date DESC").fetchall()
    finally:
        conn.close()
    prediction = get_price_prediction(current_app.config["DATABASE"])
    return render_template("market.html", market_data=market_data,
                           prediction=prediction, market_trend=trend)


@bp.route("/create-listing", methods=["POST"])
@login_required
def create_listing():
    conn = get_db()
    try:
        return _run(conn, trading_svc.create_listing,
                    acting_est_id(request.form.get("seller_est_id", 0)),
                    _form_float("credit_amount"), _form_float("price_per_credit"),
                    success=lambda r: _fill_text("Listing", r))
    finally:
        conn.close()


@bp.route("/buy-credit", methods=["POST"])
@login_required
def buy_credit():
    conn = get_db()
    try:
        return _run(conn, trading_svc.buy_from_listing,
                    _form_int("listing_id"),
                    acting_est_id(request.form.get("buyer_est_id", 0)),
                    _form_float("quantity"),
                    success=lambda r: f"Bought {r['filled']:g} credits.")
    finally:
        conn.close()


@bp.route("/place-bid", methods=["POST"])
@login_required
def place_bid():
    conn = get_db()
    try:
        return _run(conn, trading_svc.place_bid,
                    acting_est_id(request.form.get("buyer_est_id", 0)),
                    _form_float("credit_amount"), _form_float("max_price"),
                    success=lambda r: _fill_text("Bid", r))
    finally:
        conn.close()


@bp.route("/cancel-listing", methods=["POST"])
@login_required
def cancel_listing():
    conn = get_db()
    try:
        return _run(conn, trading_svc.cancel_listing,
                    _form_int("listing_id"), g.user["est_id"], g.user["role"] == "admin",
                    success=lambda r: f"Listing cancelled; {r['released']:g} credits released.")
    finally:
        conn.close()


@bp.route("/cancel-bid", methods=["POST"])
@login_required
def cancel_bid():
    conn = get_db()
    try:
        return _run(conn, trading_svc.cancel_bid,
                    _form_int("bid_id"), g.user["est_id"], g.user["role"] == "admin",
                    success=lambda r: "Bid cancelled.")
    finally:
        conn.close()


@bp.route("/transactions")
@login_required
def transactions():
    conn = get_db()
    try:
        rows = conn.execute("""
            SELECT ct.transaction_id, s.est_name AS seller, b.est_name AS buyer,
                   ct.credit_amount, ct.price_per_credit, ct.total_amount,
                   ct.status, ct.created_at
            FROM Credit_Transaction ct
            JOIN Establishment s ON ct.seller_est_id = s.est_id
            JOIN Establishment b ON ct.buyer_est_id = b.est_id
            ORDER BY ct.created_at DESC
        """).fetchall()
    finally:
        conn.close()
    return render_template("transactions.html", transactions=rows)
