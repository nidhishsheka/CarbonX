import sqlite3
from app import dialect

from tests.conftest import login

PROTECTED_GET = ["/", "/add_establishment", "/add_activity", "/emissions",
                 "/report", "/trade", "/market", "/transactions", "/admin/users"]


def test_anonymous_redirected_to_login(app):
    c = app.test_client()
    for route in PROTECTED_GET:
        r = c.get(route)
        assert r.status_code == 302 and "/login" in r.headers["Location"], route


def test_anonymous_cannot_post(app):
    c = app.test_client()
    for route in ("/buy-credit", "/create-listing", "/trade"):
        assert c.post(route, data={}).status_code == 302


def test_signup_hashes_password_and_is_never_admin(app, db_path):
    c = app.test_client()
    r = c.post("/signup", data={"username": "newco", "password": "s3cret-pass",
                                "confirm": "s3cret-pass", "role": "admin", "est_id": 1})
    assert r.status_code == 302
    row = dialect.connect(db_path).execute(
        "SELECT password_hash, role, est_id FROM App_User WHERE username='newco'").fetchone()
    assert row[0] != "s3cret-pass" and row[0].startswith(("scrypt:", "pbkdf2:"))
    assert row[1] == "company" and row[2] is None      # form can't self-promote


def test_signup_validation(app):
    c = app.test_client()
    assert c.post("/signup", data={"username": "ab", "password": "longenough1", "confirm": "longenough1"}).status_code == 400
    assert c.post("/signup", data={"username": "okname", "password": "short", "confirm": "short"}).status_code == 400
    assert c.post("/signup", data={"username": "okname", "password": "longenough1", "confirm": "different12"}).status_code == 400


def test_duplicate_username_case_insensitive(app, make_user):
    make_user("Acme")
    r = app.test_client().post("/signup", data={"username": "acme", "password": "longenough1", "confirm": "longenough1"})
    assert r.status_code == 400


def test_login_failure_and_success(app, make_user):
    make_user("acme")
    c = app.test_client()
    assert login(c, "acme", "wrong").status_code == 401
    assert login(c, "nobody", "x").status_code == 401
    assert login(c, "acme").status_code == 302
    assert c.get("/").status_code == 200


def test_no_open_redirect(app, make_user):
    make_user("acme")
    for evil in ("https://evil.com", "//evil.com", "/\\evil.com"):
        c = app.test_client()
        r = c.post(f"/login?next={evil}", data={"username": "acme", "password": "password123"})
        assert r.headers["Location"] == "/", evil


def test_logout_requires_post_and_clears_session(app, make_user):
    make_user("acme")
    c = app.test_client()
    login(c, "acme")
    assert c.get("/logout").status_code == 405
    assert c.post("/logout").status_code == 302
    assert c.get("/").status_code == 302


def test_company_forbidden_from_admin_and_direct_trade(app, make_user, two_sellers):
    a, b = two_sellers
    make_user("co", est_id=a)
    c = app.test_client(); login(c, "co")
    assert c.get("/admin/users").status_code == 403
    r = c.post("/trade", data={"seller_est_id": a, "buyer_est_id": b, "credit_amount": 1, "price_per_credit": 1})
    assert r.status_code == 403


def test_company_cannot_list_for_another_establishment(app, make_user, two_sellers, db_path):
    a, b = two_sellers
    make_user("co", est_id=a)
    c = app.test_client(); login(c, "co")
    r = c.post("/create-listing", data={"seller_est_id": b, "credit_amount": 1, "price_per_credit": 10})
    assert r.status_code == 302
    sellers = [x[0] for x in dialect.connect(db_path).execute(
        "SELECT seller_est_id FROM Credit_Listing ORDER BY listing_id DESC LIMIT 1")]
    assert sellers == [a]                       # forged seller id ignored; pinned to own establishment


def test_company_cannot_buy_as_someone_else(app, make_user, two_sellers, db_path):
    a, b = two_sellers
    make_user("co", est_id=a)
    conn = dialect.connect(db_path)
    listing = conn.execute(
        "SELECT listing_id, seller_est_id FROM Credit_Listing WHERE status='Active' AND remaining_credit >= 1 "
        "AND seller_est_id != ? LIMIT 1", (a,)).fetchone()
    assert listing, "demo data should have an active listing from another seller"
    before = conn.execute("SELECT COUNT(*) FROM Credit_Transaction WHERE buyer_est_id=?", (a,)).fetchone()[0]
    c = app.test_client(); login(c, "co")
    c.post("/buy-credit", data={"listing_id": listing[0], "buyer_est_id": b, "quantity": 1})
    after = conn.execute("SELECT COUNT(*) FROM Credit_Transaction WHERE buyer_est_id=?", (a,)).fetchone()[0]
    assert after == before + 1                  # recorded under the logged-in company, not the forged buyer


def test_unlinked_company_cannot_trade(app, make_user):
    make_user("loner")
    c = app.test_client(); login(c, "loner")
    assert c.post("/create-listing", data={"seller_est_id": 1, "credit_amount": 1, "price_per_credit": 1}).status_code == 403
    assert c.post("/buy-credit", data={"listing_id": 1, "buyer_est_id": 1, "quantity": 1}).status_code == 403


def test_company_can_register_one_establishment_and_gets_linked(app, make_user, db_path):
    make_user("startup")
    c = app.test_client(); login(c, "startup")
    r = c.post("/add_establishment", data={"entity_name": "Startup Ltd", "entity_type": "Steel",
                                           "location": "Udupi"})
    assert r.status_code == 302
    est = dialect.connect(db_path).execute("SELECT est_id FROM App_User WHERE username='startup'").fetchone()[0]
    assert est is not None
    assert c.get("/add_establishment").status_code == 403    # only one per company account


def test_admin_can_link_user_and_promote(app, make_user, db_path):
    uid = make_user("worker")
    c = app.test_client(); login(c, "admin", "admin-pass-123")
    assert c.get("/admin/users").status_code == 200
    c.post("/admin/users", data={"user_id": uid, "role": "company", "est_id": 3})
    assert dialect.connect(db_path).execute("SELECT est_id FROM App_User WHERE user_id=?", (uid,)).fetchone()[0] == 3
    assert c.post("/admin/users", data={"user_id": uid, "role": "root", "est_id": ""}).status_code == 400


def test_admin_can_trade_for_any_establishment(app, two_sellers):
    a, b = two_sellers
    c = app.test_client(); login(c, "admin", "admin-pass-123")
    r = c.post("/create-listing", data={"seller_est_id": a, "credit_amount": 1, "price_per_credit": 5})
    assert r.status_code == 302


def test_csrf_enforced_when_enabled(db_path, make_user):
    from app import create_app
    app = create_app({"DATABASE": db_path, "TESTING": True, "CSRF_ENABLED": True})
    make_user("acme")
    c = app.test_client()
    assert c.post("/login", data={"username": "acme", "password": "password123"}).status_code == 400
    page = c.get("/login").get_data(as_text=True)
    import re
    token = re.search(r'name="csrf_token" value="([^"]+)"', page).group(1)
    assert c.post("/login", data={"username": "acme", "password": "password123", "csrf_token": token}).status_code == 302


def test_production_requires_secret_key(db_path):
    import pytest
    from app import create_app
    with pytest.raises(RuntimeError):
        create_app({"DATABASE": db_path})   # not testing/debug, default dev key


def test_password_hashing_works_without_hashlib_scrypt(monkeypatch):
    """macOS system Python (LibreSSL) has no hashlib.scrypt."""
    import hashlib
    monkeypatch.delattr(hashlib, "scrypt", raising=False)
    from app.auth import hash_password, verify_password
    h = hash_password("correct horse battery")
    assert h.startswith("pbkdf2:sha256")
    assert verify_password({"password_hash": h}, "correct horse battery")
    assert not verify_password({"password_hash": h}, "wrong")
