"""The /api/ gateway: credentials, scopes, JWT, rate limits, CSRF, session-only actions, tenant isolation, service split."""
import json
from app import dialect
import re
import sqlite3

import pytest

from app import create_app
from app.db import connect
from tests.walletfx import set_balance
from app.platform import apikeys as K
from app.platform import tokens as T

T0 = 1_800_000_000.0


class Clock:
    def __init__(self, t=T0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def env(db_path, make_user):
    clock = Clock()
    app = create_app({"DATABASE": db_path, "TESTING": True, "CSRF_ENABLED": False, "CLOCK": clock, "INLINE_EVENTS": False})
    conn = dialect.connect(db_path)
    ests = [r[0] for r in conn.execute("SELECT est_id FROM Credit_Wallet ORDER BY est_id LIMIT 3")]
    conn.close()
    make_user("alice", est_id=ests[0])
    make_user("bob", est_id=ests[1])
    return {"app": app, "clock": clock, "ests": ests, "path": db_path}


def login_client(app, name, password="password123"):
    c = app.test_client()
    assert c.post("/login", data={"username": name, "password": password}).status_code == 302
    return c


def mint(env, who, scopes=("read",), rate=60, ttl=None):
    """Create a key for a user through the session API, as a person would."""
    pw = "admin-pass-123" if who == "admin" else "password123"
    c = login_client(env["app"], who, pw)
    r = c.post("/api/v1/keys", json={"name": f"{who}-key", "scopes": list(scopes), "rate_per_min": rate, **({"ttl_days": ttl} if ttl else {})})
    assert r.status_code == 201, r.get_data(as_text=True)
    return r.get_json()


def api(env):
    return env["app"].test_client()


def H(key):
    return {"X-API-Key": key}


# ------------------------------------------------------------------------------------------------ credentials
def test_anonymous_gets_401_and_key_gets_200(env):
    k = mint(env, "alice")["key"]
    assert api(env).get("/api/v1/risk").status_code == 401
    assert api(env).get("/api/v1/risk", headers=H(k)).status_code == 200
    assert api(env).get("/api/v1/risk", headers={"Authorization": f"Bearer {k}"}).status_code == 200


def test_key_acts_as_its_user_and_is_pinned_to_the_establishment(env):
    k = mint(env, "alice")["key"]
    rows = api(env).get("/api/v1/risk", headers=H(k)).get_json()
    assert {r["est_id"] for r in rows} == {env["ests"][0]}
    assert api(env).get(f"/api/v1/operations?est_id={env['ests'][1]}", headers=H(k)).status_code == 403


@pytest.mark.parametrize("make", [
    lambda k: "cx_00000000_" + "A" * 43, lambda k: k[:-1] + ("A" if k[-1] != "A" else "B"), lambda k: "nope", lambda k: "", lambda k: "cx_", lambda k: k + "x",
])
def test_bad_credentials_all_look_the_same(env, make):
    k = mint(env, "alice")["key"]
    r = api(env).get("/api/v1/risk", headers=H(make(k)) if make(k) else {"Authorization": "Bearer "})
    assert r.status_code == 401 and r.get_json() == {"error": "invalid or expired credentials"} and r.headers["WWW-Authenticate"] == "Bearer"


def test_revoked_and_expired_keys_are_refused_at_once(env):
    made = mint(env, "alice", ttl=1)
    assert api(env).get("/api/v1/risk", headers=H(made["key"])).status_code == 200
    env["clock"].t += 86400
    assert api(env).get("/api/v1/risk", headers=H(made["key"])).status_code == 401
    env["clock"].t = T0
    c = login_client(env["app"], "alice")
    assert c.delete(f"/api/v1/keys/{made['key_id']}").status_code == 200
    assert api(env).get("/api/v1/risk", headers=H(made["key"])).status_code == 401


def test_a_bad_credential_does_not_fall_back_to_the_session(env):
    c = login_client(env["app"], "alice")
    assert c.get("/api/v1/risk").status_code == 200
    assert c.get("/api/v1/risk", headers=H("cx_00000000_" + "A" * 43)).status_code == 401
    assert c.get("/api/v1/risk", headers={"Authorization": "Bearer garbage.garbage.garbage"}).status_code == 401


def test_a_good_credential_overrides_the_session_identity(env):
    bob_key = mint(env, "bob")["key"]
    c = login_client(env["app"], "alice")
    rows = c.get("/api/v1/risk", headers=H(bob_key)).get_json()
    assert {r["est_id"] for r in rows} == {env["ests"][1]}


def test_credentials_are_refused_outside_api(env):
    k = mint(env, "alice")["key"]
    for path in ("/dashboard", "/trade", "/healthz", "/login", "/"):
        r = api(env).get(path, headers=H(k))
        assert r.status_code == 401 and "only accepted on /api/" in r.get_json()["error"]
    assert api(env).get("/healthz").status_code == 200


def test_key_use_is_recorded(env):
    made = mint(env, "alice")
    api(env).get("/api/v1/risk", headers=H(made["key"]))
    conn = connect(env["path"])
    assert conn.execute("SELECT last_used_at FROM Api_Key WHERE key_id = ?", (made["key_id"],)).fetchone()[0] is not None
    conn.close()


# ------------------------------------------------------------------------------------------------ scopes
def test_read_only_key_cannot_write(env):
    k = mint(env, "alice", ["read"])["key"]
    r = api(env).post("/api/v1/calculate-emission", json={}, headers=H(k))
    assert r.status_code == 403 and "'write' scope" in r.get_json()["error"]
    assert api(env).get("/api/v1/risk", headers=H(k)).status_code == 200


def test_write_only_key_cannot_read(env):
    k = mint(env, "alice", ["write"])["key"]
    r = api(env).get("/api/v1/risk", headers=H(k))
    assert r.status_code == 403 and "'read' scope" in r.get_json()["error"]
    assert api(env).post("/api/v1/calculate-emission", json={}, headers=H(k)).status_code != 403


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
def test_every_mutating_method_needs_write(env, method):
    k = mint(env, "alice", ["read"])["key"]
    r = api(env).open("/api/v1/risk", method=method, headers=H(k))
    assert r.status_code == 403 and "'write'" in r.get_json()["error"]


def test_agent_endpoint_needs_the_agent_scope(env):
    no = mint(env, "alice", ["read", "write"])["key"]
    yes = mint(env, "alice", ["agent"])["key"]
    r = api(env).post("/api/v1/agent/ask", json={"question": "what is a dutch auction"}, headers=H(no))
    assert r.status_code == 403 and "'agent'" in r.get_json()["error"]
    assert api(env).post("/api/v1/agent/ask", json={"question": "what is a dutch auction"}, headers=H(yes)).status_code == 200


def test_admin_endpoints_need_the_admin_scope_and_the_admin_role(env):
    plain = mint(env, "admin", ["read"])["key"]
    full = mint(env, "admin", ["read", "admin"])["key"]
    co = mint(env, "alice", ["read"])["key"]
    assert api(env).get("/api/v1/events/status", headers=H(plain)).status_code == 403
    assert api(env).get("/api/v1/events/status", headers=H(full)).status_code == 200
    assert api(env).get("/api/v1/events/status", headers=H(co)).status_code == 403


def test_demoted_admin_key_loses_admin_rights_immediately(env):
    k = mint(env, "admin", ["read", "admin"])["key"]
    assert api(env).get("/api/v1/events/status", headers=H(k)).status_code == 200
    conn = connect(env["path"])
    conn.execute("UPDATE App_User SET role = 'company' WHERE username = 'admin'")
    conn.commit(); conn.close()
    assert api(env).get("/api/v1/events/status", headers=H(k)).status_code == 403


def test_session_requests_are_not_subject_to_scopes(env):
    c = login_client(env["app"], "alice")
    assert c.get("/api/v1/risk").status_code == 200 and c.post("/api/v1/calculate-emission", json={}).status_code != 403


# ------------------------------------------------------------------------------------------------ JWT
def exchange(env, key):
    r = api(env).post("/api/v1/auth/token", headers=H(key))
    assert r.status_code == 200, r.get_data(as_text=True)
    return r.get_json()


def B(tok):
    return {"Authorization": f"Bearer {tok}"}


def test_token_exchange_and_use(env):
    k = mint(env, "alice", ["read", "write"])["key"]
    t = exchange(env, k)
    assert t["token_type"] == "Bearer" and t["expires_in"] == 900 and t["scopes"] == ["read", "write"]
    claims = T.verify(t["access_token"], [T.derive_secret(env["app"].config["SECRET_KEY"])], now=T0)
    assert claims["exp"] == T0 + 900 and claims["kid"] and claims["scp"] == ["read", "write"]
    assert api(env).get("/api/v1/risk", headers=B(t["access_token"])).status_code == 200


def test_token_exchange_needs_a_key_not_a_token_or_a_session(env):
    k = mint(env, "alice")["key"]
    t = exchange(env, k)["access_token"]
    assert api(env).post("/api/v1/auth/token", headers=B(t)).status_code == 400
    assert login_client(env["app"], "alice").post("/api/v1/auth/token").status_code == 400
    assert api(env).post("/api/v1/auth/token").status_code == 401


def test_tokens_expire(env):
    t = exchange(env, mint(env, "alice")["key"])["access_token"]
    env["clock"].t = T0 + 900 + 5
    assert api(env).get("/api/v1/risk", headers=B(t)).status_code == 200
    env["clock"].t = T0 + 900 + 6
    assert api(env).get("/api/v1/risk", headers=B(t)).status_code == 401


def test_revoking_the_key_kills_its_tokens_immediately(env):
    made = mint(env, "alice")
    t = exchange(env, made["key"])["access_token"]
    assert api(env).get("/api/v1/risk", headers=B(t)).status_code == 200
    login_client(env["app"], "alice").delete(f"/api/v1/keys/{made['key_id']}")
    assert api(env).get("/api/v1/risk", headers=B(t)).status_code == 401


def test_deleting_the_user_kills_tokens(env):
    made = mint(env, "alice")
    t = exchange(env, made["key"])["access_token"]
    conn = connect(env["path"])
    conn.execute("DELETE FROM App_User WHERE username = 'alice'")
    conn.commit(); conn.close()
    assert api(env).get("/api/v1/risk", headers=B(t)).status_code == 401


def secret(env):
    return T.derive_secret(env["app"].config["SECRET_KEY"])


def test_token_cannot_be_forged_or_edited(env):
    made = mint(env, "alice")
    good = exchange(env, made["key"])["access_token"]
    h, p, s = good.split(".")
    import base64
    claims = json.loads(base64.urlsafe_b64decode(p + "=="))
    for edit in ({"sub": 1}, {"kid": 9999}, {"scp": ["read", "write", "admin"]}):
        evil = base64.urlsafe_b64encode(json.dumps({**claims, **edit}, separators=(",", ":")).encode()).rstrip(b"=").decode()
        assert api(env).get("/api/v1/risk", headers=B(f"{h}.{evil}.{s}")).status_code == 401
    other = T.issue(b"x" * 32, {"sub": claims["sub"], "kid": claims["kid"]}, now=T0)                # right claims, wrong key
    assert api(env).get("/api/v1/risk", headers=B(other)).status_code == 401
    none_alg = f"{h}.{p}."
    assert api(env).get("/api/v1/risk", headers=B(none_alg)).status_code == 401


def test_token_for_a_different_user_than_its_key_is_refused(env):
    a, b_ = mint(env, "alice"), mint(env, "bob")
    conn = connect(env["path"])
    bob_id = conn.execute("SELECT user_id FROM App_User WHERE username = 'bob'").fetchone()[0]
    conn.close()
    t = T.issue(secret(env), {"sub": bob_id, "kid": a["key_id"], "scp": ["read"]}, now=T0)        # alice's key id claimed for bob
    assert api(env).get("/api/v1/risk", headers=B(t)).status_code == 401


def test_a_token_can_only_narrow_its_keys_scopes(env):
    made = mint(env, "alice", ["read", "write"])
    conn = connect(env["path"])
    uid = conn.execute("SELECT user_id FROM App_User WHERE username = 'alice'").fetchone()[0]
    conn.close()
    narrow = T.issue(secret(env), {"sub": uid, "kid": made["key_id"], "scp": ["read"]}, now=T0)
    wide = T.issue(secret(env), {"sub": uid, "kid": made["key_id"], "scp": ["read", "write", "admin"]}, now=T0)
    assert api(env).post("/api/v1/calculate-emission", json={}, headers=B(narrow)).status_code == 403
    assert api(env).post("/api/v1/calculate-emission", json={}, headers=B(wide)).status_code != 403
    assert api(env).get("/api/v1/events/status", headers=B(wide)).status_code == 403             # admin scope never appears out of nowhere


def test_token_key_rotation_accepts_old_tokens(env):
    k = mint(env, "alice")["key"]
    t = exchange(env, k)["access_token"]
    env["app"].config["PREVIOUS_SECRET_KEYS"] = [env["app"].config["SECRET_KEY"]]
    env["app"].config["SECRET_KEY"] = "a-brand-new-secret-key"
    assert api(env).get("/api/v1/risk", headers=B(t)).status_code == 200
    env["app"].config["PREVIOUS_SECRET_KEYS"] = []
    assert api(env).get("/api/v1/risk", headers=B(t)).status_code == 401


def test_session_cookie_cannot_be_used_as_a_token(env):
    c = login_client(env["app"], "alice")
    cookie = c.get_cookie("session").value
    assert api(env).get("/api/v1/risk", headers=B(cookie)).status_code == 401


# ------------------------------------------------------------------------------------------------ rate limits
def test_key_rate_limit_headers_and_recovery(env):
    k = mint(env, "alice", rate=3)["key"]
    got = [api(env).get("/api/v1/risk", headers=H(k)) for _ in range(3)]
    assert [r.status_code for r in got] == [200, 200, 200]
    assert [r.headers["X-RateLimit-Remaining"] for r in got] == ["2", "1", "0"] and got[0].headers["X-RateLimit-Limit"] == "3"
    r = api(env).get("/api/v1/risk", headers=H(k))
    assert r.status_code == 429 and r.headers["Retry-After"] == "20" and r.headers["X-RateLimit-Remaining"] == "0" and r.get_json()["error"] == "rate limit exceeded"
    env["clock"].t += 20
    assert api(env).get("/api/v1/risk", headers=H(k)).status_code == 200


def test_keys_have_independent_buckets_and_jwt_shares_its_keys_bucket(env):
    a, b_ = mint(env, "alice", rate=2), mint(env, "alice", rate=3)
    for _ in range(2):
        api(env).get("/api/v1/risk", headers=H(a["key"]))
    assert api(env).get("/api/v1/risk", headers=H(a["key"])).status_code == 429
    assert api(env).get("/api/v1/risk", headers=H(b_["key"])).status_code == 200
    tok = exchange(env, b_["key"])["access_token"]                                              # one token for the GET above, one for this exchange; the next request uses the last
    assert api(env).get("/api/v1/risk", headers=B(tok)).status_code == 200
    assert api(env).get("/api/v1/risk", headers=B(tok)).status_code == 429


def test_scope_rejections_still_cost_a_token_but_auth_failures_do_not_touch_the_key_bucket(env):
    k = mint(env, "alice", ["write"], rate=2)["key"]
    assert api(env).get("/api/v1/risk", headers=H(k)).status_code == 403
    assert api(env).get("/api/v1/risk", headers=H("cx_00000000_" + "A" * 43)).status_code == 401
    assert api(env).post("/api/v1/calculate-emission", json={}, headers=H(k)).status_code != 429


def test_anonymous_requests_are_limited_per_ip(env):
    codes = [api(env).get("/api/v1/pricing/reference").status_code for _ in range(63)]
    assert codes[:60] == [401] * 60 and codes[60:] == [429] * 3
    env["clock"].t += 1
    assert api(env).get("/api/v1/pricing/reference").status_code == 401


def test_session_users_get_a_generous_separate_bucket(env):
    c = login_client(env["app"], "alice")
    r = c.get("/api/v1/risk")
    assert r.headers["X-RateLimit-Limit"] == "300" and r.headers["X-RateLimit-Remaining"] == "299"


def test_rate_limiting_can_be_switched_off(env):
    env["app"].config["RATE_LIMIT_ENABLED"] = False
    k = mint(env, "alice", rate=1)["key"]
    rs = [api(env).get("/api/v1/risk", headers=H(k)) for _ in range(5)]
    assert all(r.status_code == 200 and "X-RateLimit-Limit" not in r.headers for r in rs)


def test_guessing_keys_is_throttled_per_ip_even_for_a_later_correct_guess(env):
    k = mint(env, "alice")["key"]
    bad = "cx_00000000_" + "A" * 43
    codes = [api(env).get("/api/v1/risk", headers=H(bad)).status_code for _ in range(12)]
    assert codes[:10] == [401] * 10 and codes[10:] == [429, 429]
    r = api(env).get("/api/v1/risk", headers=H(k))
    assert r.status_code == 429 and r.headers["Retry-After"] == "10"
    env["clock"].t += 7
    assert api(env).get("/api/v1/risk", headers=H(k)).status_code == 200


def test_non_api_pages_are_not_rate_limited_by_the_gateway(env):
    for _ in range(80):
        assert api(env).get("/healthz").status_code == 200


# ------------------------------------------------------------------------------------------------ CSRF interplay
@pytest.fixture
def csrf_env(db_path, make_user):
    app = create_app({"DATABASE": db_path, "TESTING": True, "CSRF_ENABLED": True, "INLINE_EVENTS": False})
    make_user("carol", est_id=dialect.connect(db_path).execute("SELECT est_id FROM Credit_Wallet LIMIT 1").fetchone()[0])
    return app


def csrf_login(app, name="carol"):
    c = app.test_client()
    tok = lambda html: re.search(r'(?:name="csrf_token" value|name="csrf-token" content)="([^"]+)"', html).group(1)   # noqa: E731
    c.post("/login", data={"username": name, "password": "password123", "csrf_token": tok(c.get("/login").get_data(as_text=True))})
    return c, tok(c.get("/keys").get_data(as_text=True))


def test_csrf_protects_sessions_but_not_explicit_credentials(csrf_env):
    c, token = csrf_login(csrf_env)
    assert c.post("/api/v1/keys", json={"name": "x", "scopes": ["read", "write"]}).status_code == 400                        # session POST without token
    r = c.post("/api/v1/keys", json={"name": "x", "scopes": ["read", "write"]}, headers={"X-CSRF-Token": token})
    assert r.status_code == 201
    key = r.get_json()["key"]
    anon = csrf_env.test_client()
    r = anon.post("/api/v1/calculate-emission", json={}, headers=H(key))
    assert "CSRF" not in r.get_data(as_text=True) and r.status_code != 401                                                     # key POST needs no CSRF token (the 400 here is the empty body)
    assert anon.post("/api/v1/calculate-emission", json={}, headers=H("cx_00000000_" + "A" * 43)).status_code == 401           # bad key: 401, not a CSRF 400


def test_a_stolen_session_cookie_still_needs_csrf_even_if_a_credential_header_is_added_on_a_page(csrf_env):
    c, _ = csrf_login(csrf_env)
    r = c.post("/create-listing", data={"credit_amount": 1, "price_per_credit": 1}, headers=H("whatever"))
    assert r.status_code == 400 and "CSRF" in r.get_data(as_text=True)       # a credential header on a page is never a way round the CSRF check


def test_audit_verify_is_csrf_exempt_but_nothing_else_anonymous_is(csrf_env):
    anon = csrf_env.test_client()
    assert anon.post("/api/v1/audit/verify", json={"manifest": {}, "signature": {}}).status_code == 200
    assert anon.post("/api/v1/agent/ask", json={"question": "x"}).status_code == 400


# ------------------------------------------------------------------------------------------------ keys API
def test_keys_are_manageable_only_from_a_session(env):
    made = mint(env, "alice", ["read", "write", "agent"])
    k = made["key"]
    for method, path in (("GET", "/api/v1/keys"), ("POST", "/api/v1/keys"), ("DELETE", f"/api/v1/keys/{made['key_id']}")):
        r = api(env).open(path, method=method, json={"name": "x", "scopes": ["read"]} if method == "POST" else None, headers=H(k))
        assert r.status_code == 403 and "session" in r.get_json()["error"], (method, path)
    assert api(env).get("/api/v1/keys").status_code == 401


def test_key_creation_response_and_listing(env):
    c = login_client(env["app"], "alice")
    r = c.post("/api/v1/keys", json={"name": "reporting", "scopes": ["read"], "rate_per_min": 30, "ttl_days": 10})
    j = r.get_json()
    assert r.status_code == 201 and j["key"].startswith("cx_") and j["scopes"] == ["read"] and j["rate_per_min"] == 30 and j["expires_at"] == T0 + 10 * 86400 and "cannot be shown again" in j["warning"]
    listing = c.get("/api/v1/keys").get_json()["keys"]
    assert len(listing) == 1 and listing[0]["name"] == "reporting" and j["key"] not in json.dumps(listing) and listing[0]["status"] == "active"


@pytest.mark.parametrize("body", [None, [], "x", {}, {"name": "x"}, {"scopes": ["read"]}, {"name": "x", "scopes": ["admin"]}, {"name": "x", "scopes": ["read"], "rate_per_min": 99999},
                                  {"name": "x", "scopes": ["read"], "ttl_days": 0}, {"name": 5, "scopes": ["read"]}, {"name": "x", "scopes": "read;drop"}])
def test_bad_key_requests_are_400s(env, body):
    c = login_client(env["app"], "alice")
    r = c.post("/api/v1/keys", data=json.dumps(body) if body is not None else "not json", content_type="application/json")
    assert r.status_code == 400 and "error" in r.get_json()


def test_users_cannot_see_or_revoke_each_others_keys(env):
    a = mint(env, "alice")
    bob = login_client(env["app"], "bob", "password123")
    assert bob.get("/api/v1/keys").get_json()["keys"] == []
    assert bob.delete(f"/api/v1/keys/{a['key_id']}").status_code == 404
    assert api(env).get("/api/v1/risk", headers=H(a["key"])).status_code == 200


# ------------------------------------------------------------------------------------------------ tenant isolation
def collect_est_ids(obj, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "est_id" and isinstance(v, int):
                out.add(v)
            collect_est_ids(v, out)
    elif isinstance(obj, list):
        for v in obj:
            collect_est_ids(v, out)
    return out


def test_every_get_endpoint_refuses_or_ignores_another_establishments_id(env):
    a, b_ = env["ests"][0], env["ests"][1]
    app = env["app"]
    paths = sorted({r.rule for r in app.url_map.iter_rules() if r.rule.startswith("/api/v1/") and "GET" in r.methods and "<" not in r.rule})
    assert len(paths) >= 15
    checked = 0
    for path in paths:
        minted = mint(env, "alice", ["read"])
        k = minted["key"]                                 # a fresh key per path: the sweep must not be throttled (429) into passing vacuously
        for param in ("est_id", "establishment_id", "est"):
            r = api(env).get(f"{path}?{param}={b_}", headers=H(k))
            assert r.status_code < 500 and r.status_code != 429, (path, param, r.status_code)
            if r.status_code == 200 and r.is_json:
                ids = collect_est_ids(r.get_json(), set())
                assert ids <= {a} or path in PUBLIC_MARKET_PATHS, f"{path}?{param}= leaked establishments {sorted(ids - {a})}"
                checked += 1
        login_client(env["app"], "alice").delete(f"/api/v1/keys/{minted['key_id']}")
    assert checked >= 15


# Market-wide views legitimately list other establishments (listings, auctions: the order book is public by design).
PUBLIC_MARKET_PATHS = {"/api/v1/auctions", "/api/v1/market-intel", "/api/v1/ledger/blocks", "/api/v1/market-intel/lab"}


def test_own_data_endpoints_with_explicit_other_id_are_forbidden_not_silently_swapped(env):
    k = mint(env, "alice", ["read"])["key"]
    b_ = env["ests"][1]
    for path in (f"/api/v1/operations?est_id={b_}", f"/api/v1/webhooks?est_id={b_}", f"/api/v1/audit/report?est_id={b_}&start=2026-01-01&end=2026-02-01",
                 f"/api/v1/audit/proof?est_id={b_}&start=2026-01-01&end=2026-02-01&block_id=1"):
        assert api(env).get(path, headers=H(k)).status_code == 403, path


def test_webhooks_are_tenant_scoped(env):
    alice, bob = login_client(env["app"], "alice"), login_client(env["app"], "bob")
    env["app"].config["WEBHOOK_ALLOW_HTTP"] = False
    import app.platform.notify as N
    N_orig = N.socket.getaddrinfo
    N.socket.getaddrinfo = lambda host, port, type=None: [(2, 1, 6, "", ("93.184.216.34", port))]
    try:
        r = alice.post("/api/v1/webhooks", json={"url": "https://hooks.example.com/alice", "events": ["trade.executed"]})
        assert r.status_code == 201 and r.get_json()["secret"].startswith("whsec_")
        sub = r.get_json()["sub_id"]
        assert [w["url"] for w in alice.get("/api/v1/webhooks").get_json()["webhooks"]] == ["https://hooks.example.com/alice"]
        assert bob.get("/api/v1/webhooks").get_json()["webhooks"] == []
        assert bob.delete(f"/api/v1/webhooks/{sub}").status_code == 404
        assert alice.post("/api/v1/webhooks", json={"url": "https://hooks.example.com/x", "est_id": env["ests"][1]}).status_code == 403
        assert alice.post("/api/v1/webhooks", json={"url": "http://hooks.example.com/x"}).status_code == 400
        assert alice.post("/api/v1/webhooks", json={"url": "https://hooks.example.com/x", "events": ["bogus"]}).status_code == 400
        assert alice.post("/api/v1/webhooks", data="nope", content_type="application/json").status_code == 400
        assert alice.delete(f"/api/v1/webhooks/{sub}").status_code == 200 and alice.delete(f"/api/v1/webhooks/{sub}").status_code == 404
        admin = login_client(env["app"], "admin", "admin-pass-123")
        assert admin.post("/api/v1/webhooks", json={"url": "https://hooks.example.com/a"}).status_code == 400            # admin must name an establishment
        assert admin.post("/api/v1/webhooks", json={"url": "https://hooks.example.com/a", "est_id": env["ests"][1]}).status_code == 201
    finally:
        N.socket.getaddrinfo = N_orig


def test_event_feed_is_scoped_to_the_callers_establishment(env):
    conn = connect(env["path"])
    from app.platform import events as E
    a, b_, c_ = env["ests"]
    E.emit(conn, "trade.executed", {"transaction_id": 1, "seller_est_id": a, "buyer_est_id": b_, "credits": 1, "price": 1})
    E.emit(conn, "trade.executed", {"transaction_id": 2, "seller_est_id": b_, "buyer_est_id": c_, "credits": 1, "price": 1})
    conn.commit(); conn.close()
    alice = login_client(env["app"], "alice").get("/api/v1/events").get_json()["events"]
    assert [e["payload"]["transaction_id"] for e in alice] == [1]
    bob = login_client(env["app"], "bob").get("/api/v1/events").get_json()["events"]
    assert sorted(e["payload"]["transaction_id"] for e in bob) == [1, 2]
    admin = login_client(env["app"], "admin", "admin-pass-123").get("/api/v1/events").get_json()["events"]
    assert len(admin) == 2
    assert login_client(env["app"], "alice").get("/api/v1/events?limit=x").status_code == 400
    assert login_client(env["app"], "alice").get("/api/v1/events/status").status_code == 403


def test_unlinked_company_account_sees_no_events(env, make_user):
    make_user("nolink")
    c = login_client(env["app"], "nolink")
    assert c.get("/api/v1/events").get_json()["events"] == [] and c.get("/api/v1/webhooks").status_code == 403


# ------------------------------------------------------------------------------------------------ service split and inline delivery
def test_api_only_service_has_no_pages_and_no_login(db_path, make_user):
    app = create_app({"DATABASE": db_path, "TESTING": True, "CSRF_ENABLED": False}, service="api")
    c = app.test_client()
    for path in ("/login", "/dashboard", "/trade", "/keys", "/notifications", "/audit"):
        assert c.get(path).status_code == 404, path
    assert c.get("/healthz").status_code == 200 and c.get("/api/v1/risk").status_code == 401 and c.get("/api/v1/audit/public-key").status_code == 200
    with pytest.raises(ValueError):
        create_app({"DATABASE": db_path, "TESTING": True}, service="mystery")


def test_api_only_service_still_authenticates_keys(db_path, env):
    k = mint(env, "alice")["key"]
    app = create_app({"DATABASE": env["path"], "TESTING": True, "CLOCK": env["clock"]}, service="api")
    assert app.test_client().get("/api/v1/risk", headers=H(k)).status_code == 200


def test_inline_delivery_creates_notifications_without_a_worker(db_path, make_user):
    app = create_app({"DATABASE": db_path, "TESTING": True, "CSRF_ENABLED": False, "INLINE_EVENTS": True})
    conn = connect(db_path)
    a, b_ = [r[0] for r in conn.execute("SELECT est_id FROM Credit_Wallet ORDER BY est_id LIMIT 2")]
    conn.execute("DELETE FROM Credit_Listing"); conn.execute("UPDATE Credit_Wallet SET reserved_credit = 0")
    conn.commit(); set_balance(conn, [a, b_], 50); conn.close()
    make_user("sellr", est_id=a); make_user("buyr", est_id=b_)
    s, b = login_client(app, "sellr"), login_client(app, "buyr")
    assert s.post("/create-listing", data={"credit_amount": 10, "price_per_credit": 5}).status_code == 302
    assert b.post("/place-bid", data={"credit_amount": 4, "max_price": 6}).status_code == 302
    mine = s.get("/api/v1/notifications").get_json()
    theirs = b.get("/api/v1/notifications").get_json()
    assert mine["unread"] == 1 and "sold 4.00 credits at 5.00" in mine["notifications"][0]["body"]
    assert theirs["unread"] == 1 and "bought 4.00 credits" in theirs["notifications"][0]["body"]
    assert re.search(r'Notifications<span class="count">1</span>', s.get("/trade").get_data(as_text=True))


def test_without_inline_delivery_notifications_wait_for_the_worker(env, make_user):
    conn = connect(env["path"])
    a, b_ = env["ests"][:2]
    conn.execute("DELETE FROM Credit_Listing"); conn.execute("UPDATE Credit_Wallet SET reserved_credit = 0")
    conn.commit(); set_balance(conn, [a, b_], 50); conn.close()
    s, b = login_client(env["app"], "alice"), login_client(env["app"], "bob")
    s.post("/create-listing", data={"credit_amount": 10, "price_per_credit": 5})
    b.post("/place-bid", data={"credit_amount": 4, "max_price": 6})
    assert s.get("/api/v1/notifications").get_json()["unread"] == 0
    from app.platform.runtime import Worker
    Worker(env["path"], monitor_every=10 ** 9, clock=env["clock"]).tick()
    assert s.get("/api/v1/notifications").get_json()["unread"] == 1


def test_a_failing_inline_delivery_never_breaks_the_request(db_path, make_user, monkeypatch):
    app = create_app({"DATABASE": db_path, "TESTING": True, "CSRF_ENABLED": False, "INLINE_EVENTS": True})
    import app.platform.runtime as RT
    monkeypatch.setattr(RT, "build_dispatcher", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bus down")))
    make_user("zed")
    c = login_client(app, "zed")
    assert c.post("/api/v1/calculate-emission", json={}).status_code != 500
