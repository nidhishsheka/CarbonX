"""Audit/notification/keys endpoints and pages, end to end through HTTP."""
import re
import base64
from app import dialect
import io
import json
import sqlite3

import pytest

from app import create_app
from app.db import connect
from app.platform import audit as A
from app.platform import events as E
from app.services import trading
from tests.test_platform_gateway import H, login_client


@pytest.fixture
def env(db_path, make_user, two_sellers):
    app = create_app({"DATABASE": db_path, "TESTING": True, "CSRF_ENABLED": False, "INLINE_EVENTS": True})
    a, b = two_sellers
    make_user("alice", est_id=a)
    make_user("bob", est_id=b)
    conn = connect(db_path)
    ids = []
    for i in range(4):
        s, t = (a, b) if i % 2 == 0 else (b, a)
        ids.append(trading.direct_trade(conn, s, t, 1.0 + i, 10.0 + i)["transaction_id"])
    for i, tid in enumerate(ids):
        conn.execute("UPDATE Credit_Transaction SET created_at = ? WHERE transaction_id = ?", (f"2026-03-{10 + i:02d} 12:00:00", tid))
    conn.execute("UPDATE Event_Cursor SET last_event_id = (SELECT MAX(event_id) FROM Event_Outbox)")        # the seeding trades are history, not news
    conn.commit(); conn.close()
    third = dialect.connect(db_path).execute("SELECT est_id FROM Establishment WHERE est_id NOT IN (?, ?) LIMIT 1", (a, b)).fetchone()[0]
    return {"app": app, "a": a, "b": b, "c": third, "path": db_path, "ids": ids, "secret": app.config["SECRET_KEY"]}


def report(c, est=None, fmt="json", start="2026-03-01", end="2026-03-31"):
    q = f"start={start}&end={end}&format={fmt}" + (f"&est_id={est}" if est is not None else "")
    return c.get(f"/api/v1/audit/report?{q}")


# ------------------------------------------------------------------------------------------------ report endpoint
def test_company_gets_its_own_report_as_json_and_pdf(env):
    c = login_client(env["app"], "alice")
    j = report(c).get_json()
    assert j["manifest"]["est_id"] == env["a"] and j["manifest"]["record_count"] == 4 and len(j["records"]) == 4 and j["signature"]["alg"] == "Ed25519"
    r = report(c, fmt="pdf")
    assert r.status_code == 200 and r.mimetype == "application/pdf" and r.data.startswith(b"%PDF") and "attachment" in r.headers["Content-Disposition"]
    assert f"carbonx-audit-{env['a']}-2026-03-01-2026-03-31.pdf" in r.headers["Content-Disposition"] and r.headers["Cache-Control"] == "no-store"


def test_a_company_cannot_ask_for_another_establishments_report(env):
    c = login_client(env["app"], "alice")
    assert report(c, est=env["b"]).status_code == 403 and report(c, est=env["a"]).status_code == 200


def test_admin_must_name_an_establishment(env):
    adm = login_client(env["app"], "admin", "admin-pass-123")
    assert report(adm).status_code == 400
    assert report(adm, est=env["b"]).get_json()["manifest"]["est_id"] == env["b"]
    assert report(adm, est="x").status_code == 400


@pytest.mark.parametrize("qs", ["start=2026-03-01", "end=2026-03-31", "start=2026-03-31&end=2026-03-01", "start=2020-01-01&end=2026-03-31", "start=bad&end=bad",
                                "start=2026-03-01&end=2026-03-31&format=docx", "start=2026-03-01&end=2026-03-31&format="])
def test_bad_report_requests_are_400s(env, qs):
    assert login_client(env["app"], "alice").get(f"/api/v1/audit/report?{qs}").status_code == 400


def test_report_requires_authentication_and_the_read_scope(env):
    assert env["app"].test_client().get("/api/v1/audit/report?start=2026-03-01&end=2026-03-31").status_code == 401
    c = login_client(env["app"], "alice")
    k = c.post("/api/v1/keys", json={"name": "k", "scopes": ["write"]}).get_json()["key"]
    assert env["app"].test_client().get("/api/v1/audit/report?start=2026-03-01&end=2026-03-31", headers=H(k)).status_code == 403
    k2 = c.post("/api/v1/keys", json={"name": "k2", "scopes": ["read"]}).get_json()["key"]
    assert env["app"].test_client().get("/api/v1/audit/report?start=2026-03-01&end=2026-03-31", headers=H(k2)).status_code == 200


def test_each_report_is_recorded(env):
    c = login_client(env["app"], "alice")
    report(c); report(c, fmt="pdf")
    conn = connect(env["path"])
    assert conn.execute("SELECT COUNT(*) FROM Audit_Report WHERE est_id = ?", (env["a"],)).fetchone()[0] == 2
    conn.close()


def test_public_key_endpoint_matches_report_signatures_and_needs_no_login(env):
    pk = env["app"].test_client().get("/api/v1/audit/public-key").get_json()
    j = report(login_client(env["app"], "alice")).get_json()
    assert pk["alg"] == "Ed25519" and pk["kid"] == j["signature"]["kid"] == j["public_key"]["kid"]
    assert A.verify_signature(j["manifest"], j["signature"], public_key_b64=pk["public_key"])          # a third party, using only the published key
    assert set(pk) == {"alg", "kid", "public_key"}


# ------------------------------------------------------------------------------------------------ verify endpoint
def verify(c, **kw):
    return c.post("/api/v1/audit/verify", **kw)


def test_anyone_can_check_a_signature_and_supplied_records(env):
    j = report(login_client(env["app"], "alice")).get_json()
    anon = env["app"].test_client()
    r = verify(anon, json={"manifest": j["manifest"], "signature": j["signature"], "records": j["records"]}).get_json()
    assert r["verdict"] == "valid" and r["checks"]["records_match_root"] is True and r["checks"]["database_match"] is None and r["compared_with_database"] is False
    bad = verify(anon, json={"manifest": j["manifest"], "signature": j["signature"], "records": j["records"][1:]}).get_json()
    assert bad["verdict"] == "invalid"


def test_the_owner_gets_a_live_comparison_and_others_do_not(env):
    j = report(login_client(env["app"], "alice")).get_json()
    body = {"manifest": j["manifest"], "signature": j["signature"]}
    own = verify(login_client(env["app"], "alice"), json=body).get_json()
    assert own["verdict"] == "valid" and own["compared_with_database"] is True and own["checks"]["database_match"] is True
    other = verify(login_client(env["app"], "bob"), json=body).get_json()
    assert other["verdict"] == "valid" and other["compared_with_database"] is False and other["checks"]["database_match"] is None and "own establishment" in other["note"]
    adm = verify(login_client(env["app"], "admin", "admin-pass-123"), json=body).get_json()
    assert adm["compared_with_database"] is True


def test_verify_accepts_pdf_in_three_forms(env):
    c = login_client(env["app"], "alice")
    pdf = report(c, fmt="pdf").data
    for kwargs in ({"data": pdf, "content_type": "application/pdf"}, {"data": {"file": (io.BytesIO(pdf), "r.pdf")}, "content_type": "multipart/form-data"},
                   {"json": {"pdf_base64": base64.b64encode(pdf).decode()}}):
        r = verify(c, **kwargs)
        assert r.status_code == 200 and r.get_json()["verdict"] == "valid" and r.get_json()["compared_with_database"] is True, kwargs.keys()


def test_tampering_is_reported_through_the_endpoint(env):
    j = report(login_client(env["app"], "alice")).get_json()
    forged = dict(j["manifest"], record_count=1)
    r = verify(env["app"].test_client(), json={"manifest": forged, "signature": j["signature"]}).get_json()
    assert r["verdict"] == "invalid" and r["checks"]["signature_valid"] is False
    conn = connect(env["path"])
    for t in ("trade_block_no_update", "credit_tx_locked_update"):
        conn.execute(f"DROP TRIGGER IF EXISTS {t}")
    conn.execute("UPDATE Credit_Transaction SET credit_amount = 77 WHERE transaction_id = ?", (env["ids"][0],))
    conn.commit(); conn.close()
    r = verify(login_client(env["app"], "alice"), json={"manifest": j["manifest"], "signature": j["signature"]}).get_json()
    assert r["verdict"] == "invalid" and r["checks"]["ledger_ok_now"] is False


@pytest.mark.parametrize("kw", [{"data": "nope", "content_type": "application/json"}, {"json": []}, {"json": {"pdf_base64": "@@@"}}, {"data": b"not a pdf", "content_type": "application/pdf"},
                                {"data": {}, "content_type": "multipart/form-data"}, {"json": {"manifest": {}, "signature": {}, "records": "x"}}, {"data": b"", "content_type": "application/pdf"}])
def test_bad_verify_requests_are_400s(env, kw):
    assert verify(env["app"].test_client(), **kw).status_code == 400


def test_verify_never_500s_on_hostile_manifests(env):
    j = report(login_client(env["app"], "alice")).get_json()
    c = login_client(env["app"], "admin", "admin-pass-123")
    for m in ({"kind": "carbonx.audit"}, {**j["manifest"], "est_id": "x"}, {**j["manifest"], "est_id": None}, {**j["manifest"], "period_start": "nope"}, [], 5, {"kind": "carbonx.audit", "est_id": 1}):
        for sig in (j["signature"], {}, None, "x", {"alg": "Ed25519", "sig": 5}):
            assert verify(c, json={"manifest": m, "signature": sig}).status_code in (200, 400)


# ------------------------------------------------------------------------------------------------ proof endpoint
def test_proof_endpoint_gives_an_offline_checkable_path(env):
    c = login_client(env["app"], "alice")
    j = report(c).get_json()
    block = int(j["records"][1].split("|")[0])
    p = c.get(f"/api/v1/audit/proof?start=2026-03-01&end=2026-03-31&block_id={block}").get_json()
    assert p["root"] == j["manifest"]["merkle_root"] and p["record"] == j["records"][1]
    assert A.verify_inclusion(p["record"].encode(), [tuple(x) for x in p["path"]], j["manifest"]["merkle_root"])
    for q in ("block_id=abc", "block_id=999999", "block_id="):
        assert c.get(f"/api/v1/audit/proof?start=2026-03-01&end=2026-03-31&{q}").status_code == 400


# ------------------------------------------------------------------------------------------------ notifications
def trade_via_api(env):
    a, b = env["a"], env["b"]
    s, bu = login_client(env["app"], "alice"), login_client(env["app"], "bob")
    s.post("/create-listing", data={"credit_amount": 3, "price_per_credit": 7})
    bu.post("/place-bid", data={"credit_amount": 2, "max_price": 8})
    return s, bu


def test_notifications_api_read_and_prefs(env):
    s, bu = trade_via_api(env)
    j = s.get("/api/v1/notifications").get_json()
    assert j["unread"] == 1 and len(j["notifications"]) == 1
    nid = j["notifications"][0]["notification_id"]
    assert bu.post("/api/v1/notifications/read", json={"id": nid}).get_json()["marked"] == 0                 # not bob's
    assert s.post("/api/v1/notifications/read", json={"id": nid}).get_json()["marked"] == 1
    assert s.get("/api/v1/notifications?unread=1").get_json()["notifications"] == [] and s.get("/api/v1/notifications").get_json()["unread"] == 0
    assert s.put("/api/v1/notifications/prefs", json={"kind": "trade.executed", "enabled": False}).get_json()["prefs"]["trade.executed"] is False
    s.post("/create-listing", data={"credit_amount": 3, "price_per_credit": 7})
    bu.post("/place-bid", data={"credit_amount": 1, "max_price": 8})
    assert s.get("/api/v1/notifications").get_json()["unread"] == 0 and bu.get("/api/v1/notifications").get_json()["unread"] == 2
    assert s.post("/api/v1/notifications/read", json={"id": "x"}).status_code == 400
    assert s.get("/api/v1/notifications?limit=x").status_code == 400
    for body in ({"kind": "bogus", "enabled": True}, {"kind": "trade.executed", "enabled": "yes"}, {}):
        assert s.put("/api/v1/notifications/prefs", json=body).status_code == 400


def test_notification_pages_render_and_act(env):
    s, bu = trade_via_api(env)
    html = s.get("/notifications").get_data(as_text=True)
    assert "Credits sold" in html and re.search(r'Notifications<span class="count">1</span>', html) and "trade.executed" in html
    assert s.post("/notifications/read", data={}).status_code == 302
    assert s.get("/api/v1/notifications").get_json()["unread"] == 0
    assert s.post("/notifications/prefs", data={"pref_risk.band_changed": "on"}).status_code == 302
    prefs = s.get("/api/v1/notifications/prefs").get_json()["prefs"]
    assert prefs["risk.band_changed"] is True and prefs["trade.executed"] is False
    assert env["app"].test_client().get("/notifications").status_code == 302


def test_hostile_text_is_escaped_on_the_notification_page(env):
    conn = connect(env["path"])
    conn.execute("UPDATE Establishment SET est_name = ? WHERE est_id = ?", ("<script>alert(1)</script>", env["b"]))
    conn.commit(); conn.close()
    s, _ = trade_via_api(env)
    assert "<script>alert(1)</script>" not in s.get("/notifications").get_data(as_text=True)


# ------------------------------------------------------------------------------------------------ pages
def test_keys_page_creates_shows_once_and_revokes(env):
    c = login_client(env["app"], "alice")
    html = c.post("/keys", data={"name": "ci", "scopes": ["read", "write"], "rate_per_min": "30"}).get_data(as_text=True)
    key = __import__("re").search(r"cx_[0-9a-f]{8}_[A-Za-z0-9_-]{43}", html).group(0)
    assert "Your new key" in html
    again = c.get("/keys").get_data(as_text=True)
    assert key not in again and "ci" in again and "active" in again
    assert env["app"].test_client().get("/api/v1/risk", headers=H(key)).status_code == 200
    kid = c.get("/api/v1/keys").get_json()["keys"][0]["key_id"]
    assert c.post(f"/keys/{kid}/revoke").status_code == 302
    assert env["app"].test_client().get("/api/v1/risk", headers=H(key)).status_code == 401
    assert c.post(f"/keys/{kid}/revoke").status_code == 302                                   # already revoked: quietly ignored


@pytest.mark.parametrize("form", [{"name": "", "scopes": ["read"]}, {"name": "x"}, {"name": "x", "scopes": ["admin"]}, {"name": "x", "scopes": ["read"], "rate_per_min": "abc"},
                                  {"name": "x", "scopes": ["read"], "rate_per_min": "99999"}, {"name": "x", "scopes": ["read"], "ttl_days": "0"}])
def test_keys_page_shows_errors_without_creating_anything(env, form):
    c = login_client(env["app"], "alice")
    html = c.post("/keys", data=form).get_data(as_text=True)
    assert "Your new key" not in html and c.get("/api/v1/keys").get_json()["keys"] == []


def test_company_cannot_revoke_a_key_of_another_user_through_the_page(env):
    k = login_client(env["app"], "alice").post("/api/v1/keys", json={"name": "a", "scopes": ["read"]}).get_json()
    bob = login_client(env["app"], "bob")
    bob.post(f"/keys/{k['key_id']}/revoke")
    assert env["app"].test_client().get("/api/v1/risk", headers=H(k["key"])).status_code == 200


def test_audit_page_lists_reports_by_scope(env):
    a = login_client(env["app"], "alice")
    report(a)
    html = a.get("/audit").get_data(as_text=True)
    assert "Audit reports" in html and "2026-03-01 to 2026-03-31" in html and "Ed25519" in html and 'name="est_id"' not in html
    assert "2026-03-01" not in login_client(env["app"], "bob").get("/audit").get_data(as_text=True).split("Reports issued")[1]
    adm = login_client(env["app"], "admin", "admin-pass-123").get("/audit").get_data(as_text=True)
    assert 'name="est_id"' in adm and "2026-03-01 to 2026-03-31" in adm


def test_pages_require_login(env):
    c = env["app"].test_client()
    for p in ("/keys", "/audit", "/notifications"):
        assert c.get(p).status_code == 302


def test_nav_links_exist(env):
    html = login_client(env["app"], "alice").get("/trade").get_data(as_text=True)
    assert 'href="/notifications"' in html and 'href="/audit"' in html and 'href="/keys"' in html


def test_event_status_for_admin(env):
    adm = login_client(env["app"], "admin", "admin-pass-123")
    st = adm.get("/api/v1/events/status").get_json()
    assert st["head"] >= 4 and st["dead_letters"] == 0 and "notifications" in st["subscribers"]
