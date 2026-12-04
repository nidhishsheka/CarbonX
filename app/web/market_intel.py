"""Market intelligence page and Dutch-auction forms. Auctions use the same atomic trading engine as listings and bids."""
import math
from .. import dialect

from flask import Blueprint, abort, flash, g, redirect, render_template, request

from ..auth import acting_est_id, admin_required, login_required
from ..db import get_db
from ..market import auction as AU
from ..services import auction as auction_svc
from ..services import market_ai
from ..services.trading import TradeError

bp = Blueprint("market_intel", __name__)


def _num(name, lo=None):
    try:
        v = float(request.form[name])
    except (KeyError, ValueError):
        abort(400, f"Invalid or missing '{name}'.")
    if not math.isfinite(v) or (lo is not None and v < lo):
        abort(400, f"Invalid '{name}'.")
    return v


def _run(fn, *args, success):
    conn = get_db()
    try:
        try:
            res = fn(conn, *args)
        except TradeError as e:
            return str(e), e.status
        except dialect.IntegrityError as e:
            return f"Transaction failed: {e}", 400
    finally:
        conn.close()
    flash(success(res), "success")
    return redirect("/market-intel#auctions")


@bp.route("/market-intel")
@login_required
def market_intel():
    conn = get_db()
    try:
        auction_svc.expire_due(conn)
        est = g.user["est_id"]
        try:
            qty = float(request.args.get("quantity", 100))
            days = int(request.args.get("days", 30))
            risk = float(request.args.get("risk", 0.25))
        except ValueError:
            abort(400, "quantity, days and risk must be numbers")
        side = request.args.get("side", "buy")
        if side not in ("buy", "sell") or not (0 < qty < 1e9) or not (1 <= days <= 365) or not (0 <= risk <= 2):
            abort(400, "invalid recommendation parameters")
        ov = market_ai.overview(conn, est, qty, days, risk, side)
        auctions = auction_svc.active_auctions(conn)
        ests = conn.execute("SELECT est_id, est_name FROM Establishment ORDER BY est_name").fetchall() if g.user["role"] == "admin" else []
    finally:
        conn.close()
    return render_template("market_intel.html", o=ov, auctions=auctions, ests=ests, my_est=est, is_admin=g.user["role"] == "admin",
                           q={"quantity": qty, "days": days, "risk": risk, "side": side})


@bp.route("/market-intel/lab")
@admin_required
def lab():
    return render_template("market_lab.html", L=market_ai.lab(), theory=AU.theory_revenue(5))


@bp.route("/auction/create", methods=["POST"])
@login_required
def create():
    est = acting_est_id(request.form.get("seller_est_id", 0))
    return _run(auction_svc.create_auction, est, _num("credit_amount", 0), _num("start_price", 0), _num("reserve_price", 0),
                _num("duration_hours", 0), success=lambda r: f"Auction {r['id']} started.")


@bp.route("/auction/buy", methods=["POST"])
@login_required
def buy():
    est = acting_est_id(request.form.get("buyer_est_id", 0))
    return _run(auction_svc.buy_auction, int(_num("auction_id")), est, _num("quantity", 0),
                success=lambda r: f"Bought {r['filled']:g} credits at {r['price']:.2f}.")


@bp.route("/auction/cancel", methods=["POST"])
@login_required
def cancel():
    est = g.user["est_id"]
    return _run(auction_svc.cancel_auction, int(_num("auction_id")), est, g.user["role"] == "admin",
                success=lambda r: f"Auction cancelled; {r['released']:g} credits released.")
