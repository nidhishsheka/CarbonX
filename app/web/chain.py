"""Ledger anchoring endpoints and page.

    GET  /api/v1/anchors/status           what is pinned, what is pending (any signed-in caller)
    GET  /api/v1/anchors                  the anchors recorded for the configured chain
    GET  /api/v1/anchors/proof?block_id=  inclusion proof of one ledger block under an on-chain anchor
                                          (a company only for blocks of its own trades; administrators for any)
    POST /api/v1/anchors/check            check a proof you were given against the chain
    POST /api/v1/anchors/run              administrator: run one anchoring cycle now ({"force": true} to ignore the thresholds)
    GET  /api/v1/anchors/verify           administrator: compare the database with the chain, naming the block range of any change
    GET  /anchors                         the page
"""
import time

from flask import Blueprint, current_app, flash, g, jsonify, redirect, render_template, request

from ..auth import api_admin_required, api_login_required, login_required
from ..chain import anchoring, cycle
from ..chain.backend import ChainError
from ..db import get_db

api = Blueprint("chain_api", __name__, url_prefix="/api/v1")
pages = Blueprint("chain_pages", __name__)


def _now():
    return current_app.config.get("CLOCK", time.time)()


def _bad(msg, status=400):
    return jsonify(error=msg), status


def _registry():
    """Which history the request is about: the trade ledger (default) or the credit commitments (?registry=credits)."""
    body = request.get_json(silent=True)
    r = request.args.get("registry") or (body.get("registry") if isinstance(body, dict) else None)
    return "credits" if r == "credits" else "ledger"


def _source():
    return anchoring.CREDITS if _registry() == "credits" else anchoring.LEDGER


def _chain():
    """-> (backend, None) or (None, error response)."""
    which = _registry()
    try:
        b = anchoring.backend_from_config(current_app.config, which=which)
    except ChainError as e:
        return None, _bad(f"chain unavailable: {str(e)[:150]}", 502)
    if b is None:
        need = "CARBONX_CHAIN_RPC and CARBONX_CHAIN_CREDIT_CONTRACT" if which == "credits" else "CARBONX_CHAIN_RPC and CARBONX_CHAIN_CONTRACT"
        return None, _bad(f"{'credit-commitment' if which == 'credits' else 'ledger'} anchoring is not configured (set {need})", 404)       # a switched-off feature is not a server fault
    return b, None


def _jsonable(rows):
    return [{k: v for k, v in r.items() if k != "error" or v} for r in rows]


@api.route("/anchors/status")
@api_login_required
def anchors_status():
    chain, err = _chain()
    if err:
        return err
    conn = get_db()
    try:
        return jsonify(anchoring.status(conn, chain, source=_source()))
    finally:
        conn.close()


@api.route("/anchors")
@api_login_required
def anchors_list():
    chain, err = _chain()
    if err:
        return err
    try:
        limit = int(request.args.get("limit", 100))
    except ValueError:
        return _bad("limit must be a whole number")
    conn = get_db()
    try:
        return jsonify(anchors=_jsonable(anchoring.list_anchors(conn, chain, limit)))
    except ChainError as e:
        return _bad(f"chain unavailable: {str(e)[:150]}", 502)
    finally:
        conn.close()


def _may_see_block(conn, block_id):
    if g.user["role"] == "admin":
        return True
    est = g.user["est_id"]
    if est is None:
        return False
    if _registry() == "credits":                                              # a credit event is visible to the establishments it moved credits between
        return conn.execute("SELECT 1 FROM Credit_Event WHERE event_id = ? AND (from_est = ? OR to_est = ?)", (block_id, est, est)).fetchone() is not None
    row = conn.execute("SELECT 1 FROM Trade_Block b JOIN Credit_Transaction t ON t.transaction_id = b.transaction_id "
                       "WHERE b.block_id = ? AND (t.seller_est_id = ? OR t.buyer_est_id = ?)", (block_id, est, est)).fetchone()
    return row is not None


@api.route("/anchors/proof")
@api_login_required
def anchors_proof():
    try:
        block = int(request.args.get("block_id", ""))
    except ValueError:
        return _bad("block_id must be a whole number")
    chain, err = _chain()
    if err:
        return err
    conn = get_db()
    try:
        if not _may_see_block(conn, block):                                    # a proof contains the trade itself: same visibility as the trade
            return _bad("no such ledger block, or it is not one of your trades", 404)
        p = anchoring.proof_for(conn, chain, block, source=_source())
        if p is None:
            st = anchoring.status(conn, chain, source=_source())
            return jsonify(error="this block is not covered by a confirmed on-chain anchor yet", last_anchored_block=st.get("last_anchored_block", 0)), 404
        return jsonify(p)
    except ChainError as e:
        return _bad(f"chain unavailable: {str(e)[:150]}", 502)
    finally:
        conn.close()


@api.route("/anchors/check", methods=["POST"])
@api_login_required
def anchors_check():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return _bad("send the proof as a JSON object")
    chain, err = _chain()
    if err:
        return err
    try:
        return jsonify(valid=anchoring.check_proof_on_chain(chain, body))
    except ChainError as e:
        return _bad(f"chain unavailable: {str(e)[:150]}", 502)


@api.route("/anchors/run", methods=["POST"])
@api_admin_required
def anchors_run():
    body = request.get_json(silent=True)
    force = bool(body.get("force")) if isinstance(body, dict) else False
    chain, err = _chain()
    if err:
        return err
    conn = get_db()
    try:
        return jsonify(cycle.run(conn, chain, _now(), anchoring.settings(current_app.config), verify=False, force=force, source=_source()))
    finally:
        conn.close()


@api.route("/anchors/verify")
@api_admin_required
def anchors_verify():
    chain, err = _chain()
    if err:
        return err
    conn = get_db()
    try:
        return jsonify(anchoring.verify(conn, chain, latest_only=request.args.get("latest") in ("1", "true"), source=_source()))
    except ChainError as e:
        return _bad(f"chain unavailable: {str(e)[:150]}", 502)
    finally:
        conn.close()


# ------------------------------------------------------------------------------------------------ page
@pages.route("/anchors")
@login_required
def anchors_page():
    info, rows, error, credit_info = None, [], None, None
    conn = get_db()
    try:
        try:
            chain = anchoring.backend_from_config(current_app.config)
            if chain is not None:
                info = anchoring.status(conn, chain)
                rows = anchoring.list_anchors(conn, chain, 50) if info.get("reachable") else []
            cchain = anchoring.backend_from_config(current_app.config, which="credits")
            if cchain is not None:
                credit_info = anchoring.status(conn, cchain, source=anchoring.CREDITS)
        except ChainError as e:
            error = str(e)[:150]
    finally:
        conn.close()
    return render_template("anchors.html", info=info, rows=rows, error=error, is_admin=g.user["role"] == "admin", configured=info is not None or error is not None, verdict=None,
                           credit_info=credit_info)


@pages.route("/anchors/run", methods=["POST"])
@login_required
def anchors_run_page():
    if g.user["role"] != "admin":
        flash("Administrator access required.")
        return redirect("/anchors")
    chain = None
    try:
        chain = anchoring.backend_from_config(current_app.config)
    except ChainError as e:
        flash(f"Chain unavailable: {str(e)[:120]}")
    if chain is None:
        flash("Ledger anchoring is not configured.")
        return redirect("/anchors")
    conn = get_db()
    try:
        out = cycle.run(conn, chain, _now(), anchoring.settings(current_app.config), verify=False, force=request.form.get("force") == "1")
        a = out["anchor"]
        flash(f"Anchoring: {a['action']}" + (f" - {a['reason']}" if a.get("reason") else f" (blocks 1-{a['head_block']}, {a.get('status', '')})" if a["action"] == "anchored" else ""))
    finally:
        conn.close()
    return redirect("/anchors")


@pages.route("/anchors/verify", methods=["POST"])
@login_required
def anchors_verify_page():
    if g.user["role"] != "admin":
        flash("Administrator access required.")
        return redirect("/anchors")
    try:
        chain = anchoring.backend_from_config(current_app.config)
    except ChainError as e:
        flash(f"Chain unavailable: {str(e)[:120]}")
        return redirect("/anchors")
    if chain is None:
        flash("Ledger anchoring is not configured.")
        return redirect("/anchors")
    conn = get_db()
    try:
        info = anchoring.status(conn, chain)
        rows = anchoring.list_anchors(conn, chain, 50)
        verdict = anchoring.verify(conn, chain)
    except ChainError as e:
        flash(f"Chain unavailable: {str(e)[:120]}")
        return redirect("/anchors")
    finally:
        conn.close()
    return render_template("anchors.html", info=info, rows=rows, error=None, is_admin=True, configured=True, verdict=verdict)
