import sqlite3
from app import dialect

import pytest

from app import create_app


def attempt(client, user, pw, ip="10.0.0.1"):
    return client.post("/login", data={"username": user, "password": pw}, environ_base={"REMOTE_ADDR": ip})


def fail(client, n, user="alice", ip="10.0.0.1"):
    return [attempt(client, user, "wrong-password", ip).status_code for _ in range(n)]


@pytest.fixture
def client(app, make_user):
    make_user("alice")
    make_user("bob")
    return app.test_client()


# ------------------------------------------------------------------ login throttling
def test_lock_after_five_failures_even_for_the_right_password(client):
    assert fail(client, 5) == [401] * 5
    r = attempt(client, "alice", "password123")                  # the CORRECT password, but locked
    assert r.status_code == 429 and "Too many failed attempts" in r.get_data(as_text=True)
    assert r.headers["Retry-After"] == "900"
    assert client.get("/").status_code == 302                    # was not logged in


def test_unknown_usernames_behave_identically_so_accounts_cannot_be_enumerated(client):
    real = fail(client, 6, "alice", ip="10.0.0.2")
    fake = fail(client, 6, "no-such-user", ip="10.0.0.3")
    assert real == fake == [401] * 5 + [429]
    body_real = attempt(client, "alice", "x", ip="10.0.0.9").get_data(as_text=True)
    body_fake = attempt(client, "nobody", "x", ip="10.0.0.9").get_data(as_text=True)
    assert body_real == body_fake


def test_one_attackers_failures_do_not_lock_the_real_user_out(client):
    fail(client, 6, "alice", ip="66.6.6.6")                      # attacker, from their own address
    assert attempt(client, "alice", "password123", ip="10.0.0.1").status_code == 302   # victim logs in fine


def test_other_users_on_the_same_address_are_unaffected_below_the_ip_limit(client):
    fail(client, 5, "alice")
    assert attempt(client, "bob", "password123").status_code == 302


def test_username_matching_is_case_insensitive(client):
    for name in ("alice", "ALICE", "Alice", "aLiCe", "alice"):
        attempt(client, name, "nope")
    assert attempt(client, "ALICE", "password123").status_code == 429


def test_per_address_ceiling_blocks_password_spraying(app, make_user):
    for i in range(4):
        make_user(f"user{i}")
    app.config["LOGIN_MAX_PER_IP"] = 8
    c = app.test_client()
    codes = [attempt(c, f"user{i % 4}", "wrong", ip="7.7.7.7").status_code for i in range(9)]     # 2 per user, so no per-user lock
    assert codes[:8] == [401] * 8 and codes[8] == 429
    assert attempt(c, "user0", "password123", ip="7.7.7.7").status_code == 429       # even a valid user from that address


def test_per_username_ceiling_blocks_distributed_attacks(app, make_user):
    make_user("victim")
    app.config["LOGIN_MAX_PER_USER"] = 6
    c = app.test_client()
    for i in range(6):
        attempt(c, "victim", "guess", ip=f"20.0.0.{i}")                           # a new address every time
    assert attempt(c, "victim", "password123", ip="20.0.0.99").status_code == 429


def test_lock_expires_after_the_window(client, db_path):
    fail(client, 5)
    assert attempt(client, "alice", "password123").status_code == 429
    c = dialect.connect(db_path)
    c.execute("UPDATE Login_Attempt SET attempted_at = datetime('now', '-16 minutes')")
    c.commit(); c.close()
    assert attempt(client, "alice", "password123").status_code == 302


def test_successful_login_resets_the_counter(client):
    fail(client, 4)
    assert attempt(client, "alice", "password123").status_code == 302
    client.post("/logout")
    assert fail(client, 4) == [401] * 4                          # fresh budget, not 5 total


def test_lock_survives_a_restart_and_is_shared_between_workers(client, db_path):
    fail(client, 5)
    second_worker = create_app({"DATABASE": db_path, "TESTING": True, "CSRF_ENABLED": False})
    assert attempt(second_worker.test_client(), "alice", "password123").status_code == 429


def test_old_attempts_are_purged(client, db_path):
    c = dialect.connect(db_path)
    c.execute("INSERT INTO Login_Attempt (kind, username, ip, attempted_at) VALUES ('login_fail','old','1.1.1.1', datetime('now','-3 days'))")
    c.commit(); c.close()
    fail(client, 1)
    assert dialect.connect(db_path).execute("SELECT COUNT(*) FROM Login_Attempt WHERE username='old'").fetchone()[0] == 0


# ------------------------------------------------------------------ signup throttling
def test_signup_is_rate_limited_per_address(app):
    app.config["SIGNUP_MAX_PER_IP"] = 3
    c = app.test_client()
    def signup(name, ip="30.0.0.1"):
        return c.post("/signup", data={"username": name, "password": "longenough1", "confirm": "longenough1"},
                      environ_base={"REMOTE_ADDR": ip}).status_code
    assert [signup(f"newco{i}") for i in range(3)] == [302, 302, 302]
    c.post("/logout")
    assert signup("newco3") == 429
    assert signup("newco4", ip="31.0.0.1") == 302                   # another address is fine


# ------------------------------------------------------------------ proxy handling
def test_x_forwarded_for_is_ignored_without_a_proxy_so_it_cannot_dodge_the_lock(client):
    codes = [client.post("/login", data={"username": "alice", "password": "wrong"},
                         headers={"X-Forwarded-For": f"9.9.9.{i}"}).status_code for i in range(6)]
    assert codes == [401] * 5 + [429]


def test_x_forwarded_for_is_honoured_behind_a_trusted_proxy(db_path, make_user):
    make_user("alice")
    app = create_app({"DATABASE": db_path, "TESTING": True, "CSRF_ENABLED": False, "BEHIND_PROXY": True})
    c = app.test_client()
    c.post("/login", data={"username": "alice", "password": "wrong"}, headers={"X-Forwarded-For": "203.0.113.7"})
    row = dialect.connect(db_path).execute("SELECT ip FROM Login_Attempt").fetchone()
    assert row[0] == "203.0.113.7"


# ------------------------------------------------------------------ headers, health, misc
def test_security_headers(client):
    h = client.get("/login").headers
    assert h["X-Content-Type-Options"] == "nosniff" and h["X-Frame-Options"] == "DENY"
    assert h["Referrer-Policy"] == "same-origin" and "Strict-Transport-Security" not in h


def test_hsts_when_served_over_https(db_path):
    app = create_app({"DATABASE": db_path, "TESTING": True, "SESSION_COOKIE_SECURE": True})
    assert "max-age=31536000" in app.test_client().get("/login").headers["Strict-Transport-Security"]


def test_signed_in_pages_are_not_cacheable_but_static_files_are_unaffected(client):
    anon = client.get("/login")
    assert "no-store" not in anon.headers.get("Cache-Control", "")
    attempt(client, "alice", "password123")
    assert client.get("/").headers["Cache-Control"] == "no-store"
    assert "no-store" not in client.get("/static/style.css").headers.get("Cache-Control", "")


def test_static_files_never_need_a_login(app):
    c = app.test_client()
    c.set_cookie("session", "garbage")
    assert c.get("/static/style.css").status_code == 200


def test_healthz_is_public_minimal_and_reports_failure(app, monkeypatch):
    c = app.test_client()
    r = c.get("/healthz")
    assert r.status_code == 200 and r.get_json() == {"status": "ok"}

    def boom():
        raise sqlite3.OperationalError("disk I/O error")
    monkeypatch.setattr("app.get_db", boom)
    r = c.get("/healthz")
    assert r.status_code == 503 and r.get_json() == {"status": "unavailable"}


def test_demo_banner_only_in_demo_mode(db_path):
    on = create_app({"DATABASE": db_path, "TESTING": True, "DEMO_MODE": True}).test_client().get("/login").get_data(as_text=True)
    off = create_app({"DATABASE": db_path, "TESTING": True, "DEMO_MODE": False}).test_client().get("/login").get_data(as_text=True)
    assert "simulated data" in on and "simulated data" not in off


def test_oversized_request_bodies_are_rejected(app):
    r = app.test_client().post("/login", data={"username": "a", "password": "x" * 2_000_000})
    assert r.status_code == 413
