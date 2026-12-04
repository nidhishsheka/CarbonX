"""Credit lifecycle API.

    GET  /api/v1/credits/balance?est_id=            units held and retired (a company: its own; an administrator: any)
    GET  /api/v1/credits/holdings?est_id=           the serial ranges held
    GET  /api/v1/credits/eligibility?est_id=&vintage=   what could be issued and what blocks it
    GET  /api/v1/credits/requests                   issuance requests (own, or all for an administrator)
    POST /api/v1/credits/requests                   {"vintage": 2026, "quantity": 10, "est_id": optional for administrators}
    POST /api/v1/credits/requests/<id>/decision     administrator, NOT the requester: {"approve": true|false, "note": "..."}
    POST /api/v1/credits/retire                     {"quantity": 5, "beneficiary": "...", "reason": "...", "est_id": admin only}: permanent
    GET  /api/v1/credits/events?limit=              the hash-chained lifecycle log (own events, or all for an administrator)
    GET  /api/v1/credits/verify                     administrator: re-derive every lifecycle invariant
    GET  /api/v1/credits/commitments                administrator: current trade / credit / calculation roots and the combined value to pin
    POST /api/v1/credits/checkpoints                administrator: store the current commitments (append-only)
    GET  /api/v1/credits/checkpoints                administrator: stored checkpoints and whether each still holds
    GET  /api/v1/credits/proof?event_id=            inclusion proof of one event (a party to it, or an administrator)

Transfers happen only through the market (trading.py settles every trade by moving serials in the same transaction); there is no
free-standing transfer endpoint. The wallet (/trade page, risk, agent tools) is a read-only projection of these holdings.
"""
from flask import Blueprint, g, jsonify, request

from ..auth import api_admin_required, api_login_required
from ..db import get_db
from ..services import credit_audit as CA
from ..services import credits as C

api = Blueprint("credits_api", __name__, url_prefix="/api/v1")


def _bad(msg, status=400):
    return jsonify(error=msg), status


def _est(raw):
    """-> (est_id, error). A company is pinned to its own establishment; an administrator must say which."""
    if g.user["role"] != "admin":
        if g.user["est_id"] is None:
            return None, _bad("this account has no establishment", 403)
        if raw not in (None, "", g.user["est_id"], str(g.user["est_id"])):
            return None, _bad("not your establishment", 403)
        return g.user["est_id"], None
    try:
        return int(raw), None
    except (TypeError, ValueError):
        return None, _bad("est_id is required")


def _intarg(name, default=None, lo=1, hi=1000):
    raw = request.args.get(name)
    if raw in (None, ""):
        return default, None
    try:
        v = int(raw)
    except ValueError:
        return None, _bad(f"{name} must be an integer")
    return (v, None) if lo <= v <= hi else (None, _bad(f"{name} out of range"))


@api.route("/credits/balance")
@api_login_required
def balance():
    est, err = _est(request.args.get("est_id"))
    if err:
        return err
    conn = get_db()
    try:
        return jsonify(C.balance(conn, est))
    finally:
        conn.close()


@api.route("/credits/holdings")
@api_login_required
def holdings():
    est, err = _est(request.args.get("est_id"))
    if err:
        return err
    conn = get_db()
    try:
        return jsonify(holdings=C.holdings(conn, est))
    finally:
        conn.close()


@api.route("/credits/eligibility")
@api_login_required
def eligibility():
    est, err = _est(request.args.get("est_id"))
    if err:
        return err
    vintage, err = _intarg("vintage", lo=2000, hi=2200)
    if err or vintage is None:
        return err or _bad("vintage is required")
    conn = get_db()
    try:
        return jsonify(C.eligibility(conn, est, vintage))
    except C.CreditError as e:
        return _bad(str(e), 404)
    finally:
        conn.close()


@api.route("/credits/requests", methods=["GET"])
@api_login_required
def list_requests():
    conn = get_db()
    try:
        q, a = "SELECT * FROM Credit_Request", ()
        if g.user["role"] != "admin":
            if g.user["est_id"] is None:
                return _bad("this account has no establishment", 403)
            q, a = q + " WHERE est_id = ?", (g.user["est_id"],)
        return jsonify(requests=[dict(r) for r in conn.execute(q + " ORDER BY request_id DESC LIMIT 200", a).fetchall()])
    finally:
        conn.close()


@api.route("/credits/requests", methods=["POST"])
@api_login_required
def create_request():
    body = request.get_json(silent=True) or {}
    est, err = _est(body.get("est_id"))
    if err:
        return err
    conn = get_db()
    try:
        try:
            rid = C.request_issuance(conn, est, body.get("vintage"), body.get("quantity"), g.user["username"])
        except (C.CreditError, TypeError, ValueError) as e:
            conn.rollback()
            return _bad(str(e))
        return jsonify(request_id=rid), 201
    finally:
        conn.close()


@api.route("/credits/requests/<int:request_id>/decision", methods=["POST"])
@api_admin_required
def decision(request_id):
    body = request.get_json(silent=True) or {}
    if not isinstance(body.get("approve"), bool):
        return _bad("approve must be true or false")
    conn = get_db()
    try:
        try:
            batch = C.decide(conn, request_id, g.user["username"], approve=body["approve"], note=body.get("note"))
        except C.CreditError as e:
            conn.rollback()
            return _bad(str(e), 404 if "no such" in str(e) else 400)
        return jsonify(request_id=request_id, approved=body["approve"], batch_id=batch)
    finally:
        conn.close()


@api.route("/credits/events")
@api_login_required
def events():
    limit, err = _intarg("limit", 100, 1, 1000)
    if err:
        return err
    conn = get_db()
    try:
        q, a = "SELECT * FROM Credit_Event", ()
        if g.user["role"] != "admin":
            if g.user["est_id"] is None:
                return _bad("this account has no establishment", 403)
            q, a = q + " WHERE from_est = ? OR to_est = ?", (g.user["est_id"], g.user["est_id"])
        return jsonify(events=[dict(r) for r in conn.execute(q + " ORDER BY event_id DESC LIMIT ?", (*a, limit)).fetchall()])
    finally:
        conn.close()


@api.route("/credits/verify")
@api_admin_required
def verify():
    conn = get_db()
    try:
        return jsonify(lifecycle=C.verify(conn), checkpoints=CA.verify_checkpoints(conn))
    finally:
        conn.close()


@api.route("/credits/commitments")
@api_admin_required
def commitments():
    conn = get_db()
    try:
        return jsonify(CA.current(conn))
    finally:
        conn.close()


@api.route("/credits/checkpoints", methods=["POST"])
@api_admin_required
def make_checkpoint():
    conn = get_db()
    try:
        r = CA.checkpoint(conn, g.user["username"])
        return jsonify(r), (201 if r["new"] else 200)
    finally:
        conn.close()


@api.route("/credits/checkpoints")
@api_admin_required
def list_checkpoints():
    conn = get_db()
    try:
        rows = [dict(r) for r in conn.execute("SELECT * FROM Integrity_Checkpoint ORDER BY checkpoint_id DESC LIMIT 200").fetchall()]
        return jsonify(checkpoints=rows, check=CA.verify_checkpoints(conn))
    finally:
        conn.close()


@api.route("/credits/proof")
@api_login_required
def proof():
    event_id, err = _intarg("event_id", lo=1, hi=2**62)
    if err or event_id is None:
        return err or _bad("event_id is required")
    conn = get_db()
    try:
        if g.user["role"] != "admin":
            e = conn.execute("SELECT from_est, to_est FROM Credit_Event WHERE event_id = ?", (event_id,)).fetchone()
            if e is None or g.user["est_id"] not in (e["from_est"], e["to_est"]):
                return _bad("no such event", 404)
        p = CA.credit_proof(conn, event_id)
        return jsonify(p) if p else _bad("no such event", 404)
    finally:
        conn.close()


@api.route("/credits/retire", methods=["POST"])
@api_login_required
def retire():
    body = request.get_json(silent=True) or {}
    est, err = _est(body.get("est_id"))
    if err:
        return err
    conn = get_db()
    try:
        try:
            rid = C.retire(conn, est, body.get("quantity"), body.get("beneficiary"), body.get("reason"), g.user["username"])
        except (C.CreditError, TypeError, ValueError) as e:
            conn.rollback()
            return _bad(str(e))
        return jsonify(retirement_id=rid), 201
    finally:
        conn.close()
