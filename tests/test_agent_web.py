"""The /agent page and /api/v1/agent endpoints."""
import re
from app import dialect

import pytest

from app import create_app
from tests.test_agent_loop import Script, say, use


@pytest.fixture
def co(app, make_user, login_as, db_path):
    import sqlite3
    c = dialect.connect(db_path)
    est = c.execute("SELECT est_id FROM Credit_Wallet ORDER BY est_id LIMIT 1").fetchone()[0]
    c.close()
    make_user("acme", est_id=est)
    return login_as("acme"), est


def test_page_requires_login(app):
    r = app.test_client().get("/agent")
    assert r.status_code == 302 and "/login" in r.headers["Location"]


def test_page_lists_only_permitted_tools_and_answers(co, login_as):
    c, _ = co
    page = c.get("/agent").get_data(as_text=True)
    assert "get_wallet" in page and "platform_risk" not in page
    r = c.post("/agent", data={"question": "What is a Dutch auction?"})
    html = r.get_data(as_text=True)
    assert r.status_code == 200 and "trading.md" in html


def test_page_escapes_hostile_question(co):
    c, _ = co
    html = c.post("/agent", data={"question": "<script>alert(1)</script> credits"}).get_data(as_text=True)
    assert "<script>alert(1)</script>" not in html


def test_admin_sees_admin_tools(app, login_as):
    assert "platform_risk" in login_as("admin", "admin-pass-123").get("/agent").get_data(as_text=True)


def test_api_requires_login_and_validates_body(app, co):
    assert app.test_client().post("/api/v1/agent/ask", json={"question": "hi"}).status_code == 401
    c, _ = co
    assert c.post("/api/v1/agent/ask", data="nope", content_type="application/json").status_code == 400
    assert c.post("/api/v1/agent/ask", json=["x"]).status_code == 400
    assert c.post("/api/v1/agent/ask", json={"question": 5}).status_code == 400
    assert c.post("/api/v1/agent/ask", json={"question": "  "}).status_code == 400
    assert c.post("/api/v1/agent/ask", json={"question": "a" * 501}).status_code == 400


def test_api_answer_shape_and_own_data(co):
    c, est = co
    r = c.post("/api/v1/agent/ask", json={"question": "How many credits do I have?"})
    j = r.get_json()
    assert r.status_code == 200 and set(j) == {"answer", "engine", "calls", "sources", "grounded", "ungrounded"}
    assert j["calls"][0]["tool"] == "get_wallet" and j["calls"][0]["status"] == "ok" and j["grounded"]


def test_api_company_cannot_read_other_company_even_by_naming_it(co, db_path):
    import sqlite3
    c, est = co
    conn = dialect.connect(db_path)
    other = conn.execute("SELECT est_name FROM Establishment WHERE est_id != ? LIMIT 1", (est,)).fetchone()[0]
    conn.close()
    j = c.post("/api/v1/agent/ask", json={"question": f"What is the risk score of {other}?"}).get_json()
    assert all(x["status"] != "ok" for x in j["calls"] if x["tool"] == "get_risk_score") 


def test_tools_endpoint(co, app, login_as):
    c, _ = co
    names = {t["name"] for t in c.get("/api/v1/agent/tools").get_json()["tools"]}
    assert "get_wallet" in names and "top_anomalies" not in names
    adm = {t["name"] for t in login_as("admin", "admin-pass-123").get("/api/v1/agent/tools").get_json()["tools"]}
    assert "top_anomalies" in adm


def test_audit_endpoint_is_admin_only(co, app, login_as):
    c, _ = co
    c.post("/api/v1/agent/ask", json={"question": "how many credits do I have"})
    assert c.get("/api/v1/agent/audit").status_code in (401, 403)
    assert app.test_client().get("/api/v1/agent/audit").status_code in (401, 403)
    a = login_as("admin", "admin-pass-123")
    rows = a.get("/api/v1/agent/audit?limit=5").get_json()["audit"]
    assert 1 <= len(rows) <= 5 and rows[0]["username"] == "acme"
    assert a.get("/api/v1/agent/audit?limit=abc").status_code == 400
    assert len(a.get("/api/v1/agent/audit?limit=0").get_json()["audit"]) == 1          # clamped to at least 1


def test_injected_llm_is_used_and_still_scoped(db_path, make_user):
    import sqlite3
    conn = dialect.connect(db_path)
    e1, e2 = [r[0] for r in conn.execute("SELECT est_id FROM Credit_Wallet ORDER BY est_id LIMIT 2")]
    conn.close()
    make_user("bob", est_id=e1)
    llm = Script(use("get_wallet", {"est_id": e2}), say("done"))
    app = create_app({"DATABASE": db_path, "TESTING": True, "CSRF_ENABLED": False, "AGENT_LLM": llm})
    c = app.test_client()
    assert c.post("/login", data={"username": "bob", "password": "password123"}).status_code == 302
    j = c.post("/api/v1/agent/ask", json={"question": "balance of the other company"}).get_json()
    assert j["engine"] == "llm" and j["calls"][0]["status"] == "denied"


def test_form_post_needs_csrf_token_when_enabled(db_path, make_user):
    import sqlite3
    est = dialect.connect(db_path).execute("SELECT est_id FROM Credit_Wallet LIMIT 1").fetchone()[0]
    make_user("carl", est_id=est)
    app = create_app({"DATABASE": db_path, "TESTING": True})
    c = app.test_client()
    page = c.get("/login").get_data(as_text=True)
    tok = re.search(r'name="csrf_token" value="([^"]+)"', page)
    c.post("/login", data={"username": "carl", "password": "password123", "csrf_token": tok.group(1) if tok else ""})
    assert c.post("/agent", data={"question": "hi"}).status_code == 400
    page = c.get("/agent").get_data(as_text=True)
    tok = re.search(r'name="csrf_token" value="([^"]+)"', page).group(1)
    assert c.post("/agent", data={"question": "what is a dutch auction", "csrf_token": tok}).status_code == 200
