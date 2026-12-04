"""Credits and Integrity pages (HTML). Every action goes through services/credits.py, the same code as the JSON API."""
from datetime import date

from flask import Blueprint, flash, g, redirect, render_template, request, url_for

from ..auth import admin_required, login_required
from ..db import get_db
from ..services import credit_audit as CA
from ..services import credits as C

bp = Blueprint("credit_pages", __name__)


def _est(conn):
    """The establishment being viewed: a company's own; an administrator's choice (?est_id=) or the first establishment."""
    if g.user["role"] != "admin":
        return g.user["est_id"]
    raw = request.values.get("est_id", type=int)
    if raw:
        return raw
    row = conn.execute("SELECT est_id FROM Establishment ORDER BY est_id LIMIT 1").fetchone()
    return row[0] if row else None


def _back(est):
    return redirect(url_for("credit_pages.credits", **({"est_id": est} if g.user["role"] == "admin" and est else {})))


@bp.route("/credits")
@login_required
def credits():
    conn = get_db()
    try:
        est = _est(conn)
        if est is None:
            return render_template("credits.html", est=None, ests=[])
        vintage = request.args.get("vintage", type=int) or date.today().year
        ests = [dict(r) for r in conn.execute("SELECT est_id, est_name FROM Establishment ORDER BY est_name").fetchall()] if g.user["role"] == "admin" else []
        name = conn.execute("SELECT est_name FROM Establishment WHERE est_id = ?", (est,)).fetchone()
        reqs = [dict(r) for r in conn.execute("SELECT * FROM Credit_Request WHERE est_id = ? ORDER BY request_id DESC LIMIT 25", (est,)).fetchall()]
        events = [dict(r) for r in conn.execute("SELECT * FROM Credit_Event WHERE from_est = ? OR to_est = ? ORDER BY event_id DESC LIMIT 25", (est, est)).fetchall()]
        for e in events:
            e["serial"] = C.serial_label(conn.execute("SELECT vintage FROM Credit_Batch WHERE batch_id = ?", (e["batch_id"],)).fetchone()[0], e["serial_start"], e["serial_end"])
        return render_template("credits.html", est=est, est_name=name[0] if name else "", ests=ests, vintage=vintage, bal=C.balance(conn, est),
                               holdings=C.holdings(conn, est), ribbons=C.ribbons(conn, est), elig=C.eligibility(conn, est, vintage), requests=reqs, events=events,
                               is_admin=g.user["role"] == "admin", me=g.user["username"])
    finally:
        conn.close()


def _act(fn, ok_message):
    conn = get_db()
    try:
        est = _est(conn)
        try:
            msg = fn(conn, est)
            flash(ok_message(msg) if callable(ok_message) else ok_message, "success")
        except (C.CreditError, ValueError, TypeError) as e:
            conn.rollback()
            flash(str(e), "error")
        return _back(est)
    finally:
        conn.close()


@bp.post("/credits/request")
@login_required
def request_issuance():
    return _act(lambda conn, est: C.request_issuance(conn, est, request.form.get("vintage", type=int), request.form.get("quantity", type=int), g.user["username"]),
                "Request sent. A different administrator has to approve it before any credits exist.")


@bp.post("/credits/decide")
@admin_required
def decide():
    approve = request.form.get("decision") == "approve"
    return _act(lambda conn, est: C.decide(conn, request.form.get("request_id", type=int), g.user["username"], approve=approve, note=request.form.get("note") or None),
                "Issued: the credits now have serial numbers." if approve else "Request declined.")


@bp.post("/credits/retire")
@login_required
def retire():
    return _act(lambda conn, est: C.retire(conn, est, request.form.get("quantity", type=int), request.form.get("beneficiary"), request.form.get("reason"), g.user["username"]),
                "Retired. Those serial numbers can never be traded again.")


@bp.route("/integrity")
@login_required
def integrity():
    conn = get_db()
    try:
        admin = g.user["role"] == "admin"
        ctx = {"is_admin": admin, "cur": CA.current(conn), "lifecycle": C.verify(conn), "marks": CA.verify_checkpoints(conn)}
        ctx["checkpoints"] = [dict(r) for r in conn.execute("SELECT * FROM Integrity_Checkpoint ORDER BY checkpoint_id DESC LIMIT 25").fetchall()]
        return render_template("integrity.html", **ctx)
    finally:
        conn.close()


@bp.post("/integrity/checkpoint")
@admin_required
def make_checkpoint():
    conn = get_db()
    try:
        r = CA.checkpoint(conn, g.user["username"])
        flash("Checkpoint saved. Publish the combined value somewhere you do not control, so it can be compared later." if r["new"]
              else "Nothing has changed since the last checkpoint, so none was added.", "success")
    finally:
        conn.close()
    return redirect(url_for("credit_pages.integrity"))
