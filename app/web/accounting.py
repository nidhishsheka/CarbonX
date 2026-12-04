"""Emission calculation lineage.

    GET  /api/v1/accounting/calcs?est_id=&limit=      lineage records (a company sees only its own establishment)
    GET  /api/v1/accounting/calcs/<id>                one record with its factor metadata
    GET  /api/v1/accounting/verify                    administrator: re-derive every record from the source tables and report drift
    GET  /api/v1/accounting/reconcile                 administrator: legacy and twin totals side by side per establishment and year
    GET/POST /api/v1/accounting/calcs/<id>/evidence   supporting documents by SHA-256 (own establishment, or any for an administrator)
    POST /api/v1/accounting/calcs/<id>/review         administrator: {"decision": "verified"|"rejected", "note": "..."}; needs evidence and an independent reviewer
    GET  /api/v1/accounting/anomalies                 administrator: figures far above an establishment's own history
    GET  /accounting                                  administrator page
"""
import os
from urllib.parse import quote

from flask import Blueprint, Response, abort, current_app, flash, g, jsonify, redirect, render_template, request, url_for

from ..auth import admin_required, api_admin_required, api_login_required, login_required
from ..db import get_db
from ..services import emission_calc as EC
from ..services import evidence_store as ES

api = Blueprint("accounting_api", __name__, url_prefix="/api/v1")
pages = Blueprint("accounting_pages", __name__)


def _bad(msg, status=400):
    return jsonify(error=msg), status


def _scope_est(est_id):
    """The establishment this caller may read: its own for a company, any for an administrator. -> (est_id or None, error)"""
    if g.user["role"] == "admin":
        return est_id, None
    if g.user["est_id"] is None:
        return None, _bad("this account has no establishment", 403)
    if est_id is not None and est_id != g.user["est_id"]:
        return None, _bad("not your establishment", 403)
    return g.user["est_id"], None


def _int(name, default=None, lo=None, hi=None):
    raw = request.args.get(name)
    if raw in (None, ""):
        return default, None
    try:
        v = int(raw)
    except ValueError:
        return None, _bad(f"{name} must be an integer")
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        return None, _bad(f"{name} out of range")
    return v, None


@api.route("/accounting/calcs")
@api_login_required
def calcs():
    est, err = _int("est_id")
    if err:
        return err
    limit, err = _int("limit", 100, 1, 1000)
    if err:
        return err
    est, err = _scope_est(est)
    if err:
        return err
    conn = get_db()
    try:
        q, args = "SELECT * FROM Emission_Calc", ()
        if est is not None:
            q, args = q + " WHERE est_id = ?", (est,)
        rows = conn.execute(q + " ORDER BY calc_id DESC LIMIT ?", (*args, limit)).fetchall()
        return jsonify(calcs=[dict(r) for r in rows])
    finally:
        conn.close()


@api.route("/accounting/calcs/<int:calc_id>")
@api_login_required
def calc_one(calc_id):
    conn = get_db()
    try:
        d = EC.lineage(conn, calc_id)
        if d is None:
            return _bad("no such record", 404)
        _, err = _scope_est(d["est_id"])
        if err:
            return _bad("no such record", 404)                 # do not confirm that another company's record exists
        return jsonify(d)
    finally:
        conn.close()


@api.route("/accounting/verify")
@api_admin_required
def verify():
    conn = get_db()
    try:
        return jsonify(EC.verify(conn))
    finally:
        conn.close()


@api.route("/accounting/reconcile")
@api_admin_required
def reconcile():
    raw = request.args.get("tolerance", "0.05")
    try:
        tol = float(raw)
    except ValueError:
        return _bad("tolerance must be a number")
    if not 0 <= tol <= 1:
        return _bad("tolerance must be between 0 and 1")
    conn = get_db()
    try:
        return jsonify(rows=EC.reconcile(conn, tol), tolerance=tol)
    finally:
        conn.close()


def _owned_calc(conn, calc_id):
    """The record if this caller may touch it (its own establishment, or any for an administrator), else None."""
    d = EC.lineage(conn, calc_id)
    if d is None:
        return None
    _, err = _scope_est(d["est_id"])
    return None if err else d


@api.route("/accounting/calcs/<int:calc_id>/evidence", methods=["POST"])
@api_login_required
def add_evidence(calc_id):
    body = request.get_json(silent=True) or {}
    conn = get_db()
    try:
        if _owned_calc(conn, calc_id) is None:
            return _bad("no such record", 404)
        try:
            eid = EC.attach_evidence(conn, calc_id, body.get("description"), body.get("sha256"), g.user["username"])
        except EC.ReviewError as e:
            conn.rollback()
            return _bad(str(e))
        conn.commit()
        return jsonify(evidence_id=eid), 201
    finally:
        conn.close()


@api.route("/accounting/calcs/<int:calc_id>/evidence")
@api_login_required
def list_evidence(calc_id):
    conn = get_db()
    try:
        if _owned_calc(conn, calc_id) is None:
            return _bad("no such record", 404)
        rows = conn.execute("SELECT evidence_id, description, sha256, attached_by, attached_at FROM Calc_Evidence WHERE calc_id = ? ORDER BY evidence_id", (calc_id,)).fetchall()
        reviews = conn.execute("SELECT review_id, decision, reviewer, note, input_hash, reviewed_at FROM Calc_Review WHERE calc_id = ? ORDER BY review_id", (calc_id,)).fetchall()
        return jsonify(evidence=[dict(r) for r in rows], reviews=[dict(r) for r in reviews], effectively_verified=EC.effectively_verified(conn, calc_id))
    finally:
        conn.close()


@api.route("/accounting/calcs/<int:calc_id>/review", methods=["POST"])
@api_admin_required
def review(calc_id):
    body = request.get_json(silent=True) or {}
    conn = get_db()
    try:
        try:
            EC.review(conn, calc_id, g.user["username"], body.get("decision"), body.get("note"))
        except EC.ReviewError as e:
            conn.rollback()
            return _bad(str(e), 404 if "no such" in str(e) else 400)
        conn.commit()
        return jsonify(calc_id=calc_id, status=body.get("decision"))
    finally:
        conn.close()


@api.route("/accounting/anomalies")
@api_admin_required
def anomalies():
    conn = get_db()
    try:
        return jsonify(anomalies=EC.anomalies(conn))
    finally:
        conn.close()


# ------------------------------------------------------------------------------------------------ pages
PAGE_SIZE = 40


def _fingerprint():
    """-> (sha256 hex, suggested description). The browser hashes the chosen file locally (shell.js) and sends only the fingerprint, so the
    document itself never reaches the server (and the 1 MB request limit does not matter)."""
    return (request.form.get("sha256") or "").strip().lower(), (request.form.get("filename") or "").strip()


def _pick_est(conn):
    """-> (est_id or None, error). A company is pinned to its own establishment; an administrator may filter (None = all)."""
    if g.user["role"] == "admin":
        return request.values.get("est_id", type=int), None
    return g.user["est_id"], (None if g.user["est_id"] is not None else "no establishment")


@pages.route("/accounting")
@login_required
def page():
    conn = get_db()
    try:
        admin = g.user["role"] == "admin"
        est, err = _pick_est(conn)
        if err:
            return render_template("accounting.html", no_est=True, admin=admin)
        year = request.args.get("year") or None
        state = request.args.get("state") or None
        if state not in (None,) + EC.STATES:
            state = None
        pg = max(request.args.get("page", 1, type=int) or 1, 1)
        rows = EC.queue(conn, est, year, state, PAGE_SIZE + 1, (pg - 1) * PAGE_SIZE)
        years = [r[0] for r in conn.execute("SELECT DISTINCT SUBSTR(period, 1, 4) FROM Emission_Calc" + (" WHERE est_id = ?" if est else "") + " ORDER BY 1 DESC",
                                            (est,) if est else ()).fetchall()]
        ctx = dict(admin=admin, no_est=False, est=est, year=year, state=state, page=pg, more=len(rows) > PAGE_SIZE, rows=rows[:PAGE_SIZE], years=years,
                   counts=EC.state_counts(conn, est, year), labels=EC.STATE_LABEL, states=EC.STATES,
                   ests=[dict(r) for r in conn.execute("SELECT est_id, est_name FROM Establishment ORDER BY est_name").fetchall()] if admin else [])
        if admin:
            ctx.update(verdict=EC.verify(conn), reconcile=EC.reconcile(conn))
        return render_template("accounting.html", **ctx)
    finally:
        conn.close()


@pages.route("/accounting/<int:calc_id>")
@login_required
def detail(calc_id):
    conn = get_db()
    try:
        if _owned_calc(conn, calc_id) is None:
            abort(404)
        d = EC.lineage(conn, calc_id)
        state = conn.execute("SELECT state FROM (" + EC._STATE_SQL + ") q WHERE calc_id = ?", (calc_id,)).fetchone()[0]
        est_name = conn.execute("SELECT est_name FROM Establishment WHERE est_id = ?", (d["est_id"],)).fetchone()[0]
        evidence = [dict(r) for r in conn.execute("SELECT e.*, f.filename AS file_name, f.mime AS file_mime, f.size_bytes AS file_size FROM Calc_Evidence e "
                                                  "LEFT JOIN Evidence_File f ON f.evidence_id = e.evidence_id WHERE e.calc_id = ? ORDER BY e.evidence_id", (calc_id,)).fetchall()]
        reviews = [dict(r) for r in conn.execute("SELECT * FROM Calc_Review WHERE calc_id = ? ORDER BY review_id", (calc_id,)).fetchall()]
        flagged = any(a["calc_id"] == calc_id for a in EC.anomalies(conn, d["est_id"]))
        suppliers = sorted({e["attached_by"] for e in evidence})
        return render_template("accounting_calc.html", c=d, est_name=est_name, state=state, label=EC.STATE_LABEL[state], evidence=evidence, reviews=reviews,
                               flagged=flagged, suppliers=suppliers, admin=g.user["role"] == "admin", me=g.user["username"],
                               known=[{"sha256": e["sha256"], "description": e["description"], "when": str(e["attached_at"])[:10]} for e in evidence])
    finally:
        conn.close()


def _act(calc_id, fn, ok):
    conn = get_db()
    try:
        if _owned_calc(conn, calc_id) is None:
            abort(404)
        try:
            fn(conn)
            conn.commit()
            flash(ok, "success")
        except EC.ReviewError as e:
            conn.rollback()
            flash(str(e), "error")
        return redirect(url_for("accounting_pages.detail", calc_id=calc_id))
    finally:
        conn.close()


@pages.post("/accounting/<int:calc_id>/evidence")
@login_required
def add_evidence_page(calc_id):
    def go(conn):
        digest, fname = _fingerprint()
        desc = (request.form.get("description") or "").strip() or (fname or "")
        EC.attach_evidence(conn, calc_id, desc, digest, g.user["username"])
    return _act(calc_id, go, "Evidence attached. Only its fingerprint is stored, so keep the original file safe.")


def evidence_dir():
    """Where evidence documents live: CARBONX_EVIDENCE_DIR, else an 'evidence' folder beside a SQLite file, else ./data/evidence."""
    base = current_app.config.get("EVIDENCE_DIR")
    if base:
        return base
    db = str(current_app.config.get("DATABASE") or "")
    if db and not db.startswith(("postgres://", "postgresql://")):
        return os.path.join(os.path.dirname(os.path.abspath(db)), "evidence")
    return os.path.join(current_app.config.get("BASE_DIR", os.getcwd()), "data", "evidence")


@pages.post("/accounting/<int:calc_id>/evidence-file")
@login_required
def add_evidence_file(calc_id):
    up = request.files.get("document")
    if up is None or not up.filename:
        flash("Choose a file to upload.", "error")
        return redirect(url_for("accounting_pages.detail", calc_id=calc_id))
    data = up.read(ES.MAX_BYTES + 1)
    return _act(calc_id, lambda conn: ES.attach_file(conn, evidence_dir(), calc_id, request.form.get("description"), up.filename, data, g.user["username"]),
                "Document uploaded and fingerprinted. A reviewer can open it from this page.")


@pages.route("/accounting/evidence/<int:evidence_id>/file")
@login_required
def download_evidence(evidence_id):
    conn = get_db()
    try:
        f = ES.file_of(conn, evidence_id)
        if f is None or _owned_calc(conn, f["calc_id"]) is None:
            abort(404)
        try:
            data = ES.load(evidence_dir(), f["sha256"])
        except ES.EvidenceFileError as e:
            flash(str(e), "error")
            return redirect(url_for("accounting_pages.detail", calc_id=f["calc_id"]))
        resp = Response(data, mimetype=f["mime"])
        resp.headers["Content-Disposition"] = "attachment; filename*=UTF-8''" + quote(f["filename"])
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Content-Security-Policy"] = "sandbox; default-src 'none'"
        resp.headers["Cache-Control"] = "private, no-store"
        return resp
    finally:
        conn.close()


@pages.post("/accounting/<int:calc_id>/review")
@admin_required
def review_page(calc_id):
    verified = request.form.get("decision") == "verified"
    return _act(calc_id, lambda conn: EC.review(conn, calc_id, g.user["username"], "verified" if verified else "rejected", request.form.get("note")),
                "Verified. This figure now counts toward credit issuance." if verified else "Rejected. The figure will need new evidence.")


@pages.post("/accounting/bulk-evidence")
@login_required
def bulk_evidence():
    conn = get_db()
    try:
        est, err = _pick_est(conn)
        if err or est is None:
            abort(403)
        year = request.form.get("year", type=int)
        try:
            digest, fname = _fingerprint()
            n = EC.attach_evidence_bulk(conn, est, year, (request.form.get("description") or "").strip() or (fname or ""), digest, g.user["username"])
            conn.commit()
            flash(f"Attached to {n} figure{'s' if n != 1 else ''} with no evidence yet." if n else "Every figure for that year already has evidence.", "success")
        except EC.ReviewError as e:
            conn.rollback()
            flash(str(e), "error")
        return redirect(url_for("accounting_pages.page", **({"est_id": est, "year": year} if g.user["role"] == "admin" else {"year": year})))
    finally:
        conn.close()
