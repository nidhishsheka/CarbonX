"""Phase 9 endpoints: tokens and API keys, notifications and webhooks, event feed, verifiable audit reports (+ their pages)."""
import base64
import json
import time

from flask import Blueprint, Response, current_app, g, jsonify, redirect, render_template, request

from ..auth import api_admin_required, api_login_required, api_session_required, login_required
from ..db import get_db
from ..platform import apikeys, audit, events, notify, tokens
from ..platform.gateway import _jwt_secrets

api = Blueprint("platform_api", __name__, url_prefix="/api/v1")
pages = Blueprint("platform_pages", __name__)
TOKEN_TTL = 900


def _json_body():
    body = request.get_json(silent=True)
    return body if isinstance(body, dict) else None


def _bad(msg, status=400):
    return jsonify(error=msg), status


def _scoped_est(arg=None):
    """The establishment this request may act on: a company only its own; an administrator must name one."""
    if g.user["role"] == "admin":
        try:
            est = int(arg)
        except (TypeError, ValueError):
            return None, _bad("est_id is required")
        return est, None
    if g.user["est_id"] is None:
        return None, _bad("your account is not linked to an establishment", 403)
    if arg not in (None, "") and str(arg) != str(g.user["est_id"]):
        return None, _bad("you can only act for your own establishment", 403)
    return g.user["est_id"], None


# ------------------------------------------------------------------------------------------------ token exchange
@api.route("/auth/token", methods=["POST"])
@api_login_required
def auth_token():
    """Exchange an API key (X-API-Key header) for a short-lived bearer token. Revoking the key kills the token at once."""
    auth = g.get("auth")
    if auth is None or auth["method"] != "key":
        return _bad("send your API key in the X-API-Key header", 400)
    scopes = sorted(auth["scopes"])
    tok = tokens.issue(_jwt_secrets(current_app)[0], {"sub": g.user["user_id"], "kid": auth["key_id"], "scp": scopes},
                       ttl=TOKEN_TTL, now=current_app.config.get("CLOCK", time.time)())
    return jsonify(access_token=tok, token_type="Bearer", expires_in=TOKEN_TTL, scopes=scopes)


# ------------------------------------------------------------------------------------------------ API keys (session only)
@api.route("/keys", methods=["GET"])
@api_session_required
def keys_list():
    conn = get_db()
    try:
        return jsonify(keys=apikeys.list_for(conn, g.user["user_id"], current_app.config.get("CLOCK", time.time)()))
    finally:
        conn.close()


@api.route("/keys", methods=["POST"])
@api_session_required
def keys_create():
    b = _json_body()
    if b is None:
        return _bad("send a JSON object: {\"name\": ..., \"scopes\": [...]}")
    conn = get_db()
    try:
        made = apikeys.create(conn, g.user, b.get("name"), b.get("scopes"), b.get("rate_per_min", 60), b.get("ttl_days"), now=current_app.config.get("CLOCK", time.time)())
    except apikeys.KeyError_ as e:
        return _bad(str(e))
    finally:
        conn.close()
    made["warning"] = "Copy the key now: it cannot be shown again."
    return jsonify(made), 201


@api.route("/keys/<int:key_id>", methods=["DELETE"])
@api_session_required
def keys_revoke(key_id):
    conn = get_db()
    try:
        apikeys.revoke(conn, key_id, g.user["user_id"])
    except apikeys.KeyError_:
        return _bad("key not found", 404)
    finally:
        conn.close()
    return jsonify(revoked=key_id)


# ------------------------------------------------------------------------------------------------ notifications
@api.route("/notifications")
@api_login_required
def notifications():
    try:
        limit = int(request.args.get("limit", 50))
    except ValueError:
        return _bad("limit must be an integer")
    conn = get_db()
    try:
        return jsonify(unread=notify.unread_count(conn, g.user["user_id"]),
                       notifications=notify.list_for(conn, g.user["user_id"], request.args.get("unread") in ("1", "true"), limit))
    finally:
        conn.close()


@api.route("/notifications/read", methods=["POST"])
@api_login_required
def notifications_read():
    b = _json_body() or {}
    nid = b.get("id")
    if nid is not None and (isinstance(nid, bool) or not isinstance(nid, int)):
        return _bad("id must be an integer")
    conn = get_db()
    try:
        return jsonify(marked=notify.mark_read(conn, g.user["user_id"], nid))
    finally:
        conn.close()


@api.route("/notifications/prefs", methods=["GET", "PUT"])
@api_login_required
def notification_prefs():
    conn = get_db()
    try:
        if request.method == "PUT":
            b = _json_body()
            if b is None or not isinstance(b.get("enabled"), bool):
                return _bad("send {\"kind\": ..., \"enabled\": true|false}")
            try:
                notify.set_pref(conn, g.user["user_id"], b.get("kind"), b["enabled"])
            except notify.WebhookError as e:
                return _bad(str(e))
        return jsonify(prefs=notify.prefs(conn, g.user["user_id"]))
    finally:
        conn.close()


# ------------------------------------------------------------------------------------------------ webhooks
@api.route("/webhooks", methods=["GET", "POST"])
@api_login_required
def webhooks():
    b = _json_body() if request.method == "POST" else None
    est, err = _scoped_est((b or {}).get("est_id") if request.method == "POST" else request.args.get("est_id"))
    if err:
        return err
    conn = get_db()
    try:
        if request.method == "GET":
            return jsonify(webhooks=notify.list_webhooks(conn, est))
        if b is None:
            return _bad("send {\"url\": ..., \"events\": [...]}")
        try:
            made = notify.create_webhook(conn, est, b.get("url"), b.get("events"), g.user["user_id"], allow_http=current_app.config.get("WEBHOOK_ALLOW_HTTP", False))
        except notify.WebhookError as e:
            return _bad(str(e))
        made["warning"] = "Copy the signing secret now: it cannot be shown again."
        return jsonify(made), 201
    finally:
        conn.close()


@api.route("/webhooks/<int:sub_id>", methods=["DELETE"])
@api_login_required
def webhook_delete(sub_id):
    conn = get_db()
    try:
        row = conn.execute("SELECT est_id FROM Webhook_Sub WHERE sub_id = ?", (sub_id,)).fetchone()
        if row is None or (g.user["role"] != "admin" and row["est_id"] != g.user["est_id"]):
            return _bad("webhook not found", 404)
        notify.delete_webhook(conn, row["est_id"], sub_id)
        return jsonify(deleted=sub_id)
    finally:
        conn.close()


# ------------------------------------------------------------------------------------------------ events
@api.route("/events")
@api_login_required
def events_feed():
    try:
        limit = int(request.args.get("limit", 50))
    except ValueError:
        return _bad("limit must be an integer")
    conn = get_db()
    try:
        est = None if g.user["role"] == "admin" else (g.user["est_id"] if g.user["est_id"] is not None else -1)
        return jsonify(events=events.recent(conn, limit, est))
    finally:
        conn.close()


@api.route("/events/status")
@api_admin_required
def events_status():
    conn = get_db()
    try:
        return jsonify(events.status(conn))
    finally:
        conn.close()


# ------------------------------------------------------------------------------------------------ audit reports
def _secret():
    return current_app.config["SECRET_KEY"]


@api.route("/audit/public-key")
def audit_public_key():
    return jsonify(audit.public_key_info(_secret()))


@api.route("/audit/report")
@api_login_required
def audit_report():
    est, err = _scoped_est(request.args.get("est_id"))
    if err:
        return err
    start, end = request.args.get("start"), request.args.get("end")
    fmt = request.args.get("format", "pdf")
    if fmt not in ("pdf", "json"):
        return _bad("format must be pdf or json")
    conn = get_db()
    try:
        issued = audit.issue(conn, est, start, end, _secret(), g.user["user_id"], now=current_app.config.get("CLOCK", time.time)())
    except audit.AuditError as e:
        return _bad(str(e))
    finally:
        conn.close()
    if fmt == "json":
        return jsonify(manifest=issued["manifest"], signature=issued["signature"], public_key=issued["public_key"],
                       records=[r["record"].decode("utf-8") for r in issued["records"]])
    try:
        pdf = audit.render_pdf(issued["manifest"], issued["signature"], issued["records"], issued["public_key"])
    except ImportError as e:                                      # reportlab missing in this environment
        current_app.logger.error("audit PDF needs reportlab: %s", e)
        return jsonify(error="PDF rendering needs the 'reportlab' package: pip install -r requirements.txt. "
                             "Use format=json to get the signed report without it."), 503
    name = f"carbonx-audit-{est}-{issued['manifest']['period_start']}-{issued['manifest']['period_end']}.pdf"
    return Response(pdf, mimetype="application/pdf", headers={"Content-Disposition": f'attachment; filename="{name}"', "Cache-Control": "no-store"})


@api.route("/audit/verify", methods=["POST"])
def audit_verify():
    """Anyone may check a manifest's signature (and supplied records). Comparison with the live database needs sign-in and
    is limited to the user's own establishment (administrators: any)."""
    ctype = (request.content_type or "").split(";")[0].strip()
    doc, records = None, None
    if ctype == "application/pdf":
        doc = audit.extract(request.get_data())
    elif ctype == "multipart/form-data":
        f = request.files.get("file")
        doc = audit.extract(f.read()) if f else None
    else:
        b = _json_body()
        if b is not None:
            if "pdf_base64" in b:
                try:
                    doc = audit.extract(base64.b64decode(b["pdf_base64"], validate=True))
                except Exception:                                      # noqa: BLE001
                    doc = None
            else:
                doc, records = {"manifest": b.get("manifest"), "signature": b.get("signature")}, b.get("records")
                if records is not None and not isinstance(records, list):
                    return _bad("records must be a list of strings")
    if not isinstance(doc, dict):
        return _bad("send a report PDF (application/pdf or multipart 'file') or JSON {manifest, signature[, records]}")
    conn, compare = None, False
    try:
        m = doc.get("manifest") if isinstance(doc.get("manifest"), dict) else {}
        if g.user is not None and (g.user["role"] == "admin" or (g.user["est_id"] is not None and m.get("est_id") == g.user["est_id"])):
            compare = True
            conn = get_db()
        res = audit.verify(doc, _secret(), conn=conn, records=records, public_key_b64=None)
    finally:
        if conn is not None:
            conn.close()
    res["compared_with_database"] = compare
    if g.user is not None and not compare:
        res["note"] = "Signature checked. Comparison with the live ledger is only available for your own establishment."
    return jsonify(res), 200


@api.route("/audit/proof")
@api_login_required
def audit_proof():
    est, err = _scoped_est(request.args.get("est_id"))
    if err:
        return err
    try:
        block = int(request.args.get("block_id", ""))
    except ValueError:
        return _bad("block_id must be an integer")
    conn = get_db()
    try:
        return jsonify(audit.proof_for(conn, est, request.args.get("start"), request.args.get("end"), block))
    except audit.AuditError as e:
        return _bad(str(e))
    finally:
        conn.close()


# ------------------------------------------------------------------------------------------------ pages
@pages.route("/notifications")
@login_required
def notifications_page():
    conn = get_db()
    try:
        items = notify.list_for(conn, g.user["user_id"], False, 100)
        prefs = notify.prefs(conn, g.user["user_id"])
        feed = events.recent(conn, 15, None if g.user["role"] == "admin" else (g.user["est_id"] if g.user["est_id"] is not None else -1))
    finally:
        conn.close()
    return render_template("notifications.html", items=items, prefs=prefs, feed=feed)


@pages.route("/notifications/read", methods=["POST"])
@login_required
def notifications_read_page():
    conn = get_db()
    try:
        raw = request.form.get("id")
        notify.mark_read(conn, g.user["user_id"], int(raw) if raw and raw.isdigit() else None)
    finally:
        conn.close()
    return redirect("/notifications")


@pages.route("/notifications/prefs", methods=["POST"])
@login_required
def notifications_prefs_page():
    conn = get_db()
    try:
        for kind in events.EVENT_TYPES:
            notify.set_pref(conn, g.user["user_id"], kind, request.form.get(f"pref_{kind}") == "on")
    finally:
        conn.close()
    return redirect("/notifications")


@pages.route("/keys", methods=["GET", "POST"])
@login_required
def keys_page():
    conn, made, error = get_db(), None, None
    try:
        if request.method == "POST":
            try:
                scopes = request.form.getlist("scopes")
                rate = int(request.form.get("rate_per_min") or 60)
                ttl = request.form.get("ttl_days")
                made = apikeys.create(conn, g.user, request.form.get("name", ""), scopes, rate, int(ttl) if ttl else None, now=current_app.config.get("CLOCK", time.time)())
            except (apikeys.KeyError_, ValueError) as e:
                error = str(e) if isinstance(e, apikeys.KeyError_) else "rate and expiry must be whole numbers"
        keys = apikeys.list_for(conn, g.user["user_id"], current_app.config.get("CLOCK", time.time)())
        hooks = notify.list_webhooks(conn, g.user["est_id"]) if g.user["est_id"] is not None else []
    finally:
        conn.close()
    return render_template("keys.html", keys=keys, made=made, error=error, hooks=hooks, scopes=sorted(apikeys.ROLE_SCOPES[g.user["role"]], key=apikeys.SCOPES.index),
                           event_types=list(events.EVENT_TYPES))


@pages.route("/keys/<int:key_id>/revoke", methods=["POST"])
@login_required
def keys_revoke_page(key_id):
    conn = get_db()
    try:
        try:
            apikeys.revoke(conn, key_id, g.user["user_id"])
        except apikeys.KeyError_:
            pass
    finally:
        conn.close()
    return redirect("/keys")


@pages.route("/audit")
@login_required
def audit_page():
    conn = get_db()
    try:
        ests = [dict(r) for r in conn.execute("SELECT est_id, est_name FROM Establishment ORDER BY est_name")] if g.user["role"] == "admin" else []
        past = [dict(r) for r in conn.execute(
            "SELECT report_id, est_id, period_start, period_end, record_count, merkle_root, created_at FROM Audit_Report "
            + ("" if g.user["role"] == "admin" else "WHERE est_id = ? ") + "ORDER BY report_id DESC LIMIT 20",
            () if g.user["role"] == "admin" else (g.user["est_id"] if g.user["est_id"] is not None else -1,))]
    finally:
        conn.close()
    return render_template("audit.html", ests=ests, past=past, key=audit.public_key_info(_secret()))
