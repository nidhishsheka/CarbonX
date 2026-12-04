"""API keys and the rate limiter."""
import sqlite3
from app import dialect

import pytest

from app.db import connect
from app.platform import apikeys as K
from app.platform import ratelimit as R

NOW = 1_800_000_000.0


@pytest.fixture
def conn(db_path):
    c = connect(db_path)
    yield c
    c.close()


@pytest.fixture
def users(conn):
    from app.auth import create_user
    est = conn.execute("SELECT est_id FROM Establishment ORDER BY est_id LIMIT 1").fetchone()[0]
    co = create_user(conn, "keyco", "password123", "company", est)
    ad = create_user(conn, "keyad", "password123", "admin")
    conn.commit()
    row = lambda uid: conn.execute("SELECT * FROM App_User WHERE user_id = ?", (uid,)).fetchone()   # noqa: E731
    return row(co), row(ad)


# ------------------------------------------------------------------------------------------------ keys
def test_generated_keys_have_the_documented_shape_and_are_unique():
    seen = set()
    for _ in range(50):
        key, prefix, digest = K.generate()
        assert K.KEY_RE.match(key) and key.startswith(f"cx_{prefix}_") and len(digest) == 64 and key not in seen
        seen.add(key)


def test_only_a_hash_is_stored(conn, users):
    made = K.create(conn, users[0], "ci", ["read"], now=NOW)
    row = conn.execute("SELECT * FROM Api_Key WHERE key_id = ?", (made["key_id"],)).fetchone()
    assert made["key"] not in "".join(str(v) for v in tuple(row)) and row["secret_hash"] != made["key"]
    assert row["prefix"] == made["prefix"] and row["scopes"] == "read"


def test_authenticate_accepts_the_key_and_returns_its_user(conn, users):
    made = K.create(conn, users[0], "ci", ["read", "write"], now=NOW)
    krow, user = K.authenticate(conn, made["key"], now=NOW + 1)
    assert krow["key_id"] == made["key_id"] and user["username"] == "keyco"


@pytest.mark.parametrize("mutate", [lambda k: k[:-1] + ("A" if k[-1] != "A" else "B"), lambda k: k + "x", lambda k: k[:-1], lambda k: k.upper(),
                                    lambda k: "cx_00000000_" + k.split("_", 2)[2], lambda k: "", lambda k: " " + k, lambda k: k + "\n"])
def test_wrong_keys_all_fail_the_same_way(conn, users, mutate):
    made = K.create(conn, users[0], "ci", ["read"], now=NOW)
    with pytest.raises(K.AuthFailed):
        K.authenticate(conn, mutate(made["key"]), now=NOW)


@pytest.mark.parametrize("junk", [None, 5, b"cx_", ["x"], "x" * 500, "cx_zzzzzzzz_" + "A" * 43])
def test_non_keys_fail_cleanly(conn, junk):
    with pytest.raises(K.AuthFailed):
        K.authenticate(conn, junk, now=NOW)


def test_expiry_is_exact(conn, users):
    made = K.create(conn, users[0], "ci", ["read"], ttl_days=1, now=NOW)
    assert K.authenticate(conn, made["key"], now=NOW + 86399.9)
    with pytest.raises(K.AuthFailed):
        K.authenticate(conn, made["key"], now=NOW + 86400)


def test_revocation_is_immediate_and_owner_only(conn, users):
    co, ad = users
    made = K.create(conn, co, "ci", ["read"], now=NOW)
    with pytest.raises(K.KeyError_):
        K.revoke(conn, made["key_id"], ad["user_id"])                 # someone else's key looks like "not found"
    assert K.authenticate(conn, made["key"], now=NOW)
    K.revoke(conn, made["key_id"], co["user_id"])
    with pytest.raises(K.AuthFailed):
        K.authenticate(conn, made["key"], now=NOW)
    with pytest.raises(K.KeyError_):
        K.revoke(conn, made["key_id"], co["user_id"])                 # already revoked
    with pytest.raises(K.KeyError_):
        K.revoke(conn, 99999)


def test_deleted_user_invalidates_keys(conn, users):
    made = K.create(conn, users[0], "ci", ["read"], now=NOW)
    conn.execute("DELETE FROM App_User WHERE user_id = ?", (users[0]["user_id"],))
    conn.commit()
    with pytest.raises(K.AuthFailed):
        K.authenticate(conn, made["key"], now=NOW)


def test_scopes_are_limited_by_role(conn, users):
    co, ad = users
    with pytest.raises(K.KeyError_, match="admin"):
        K.create(conn, co, "x", ["read", "admin"], now=NOW)
    assert K.create(conn, ad, "x", ["admin", "read"], now=NOW)["scopes"] == ["read", "admin"]     # canonical order
    for bad in ([], None, "", ["nope"], [1], "read;write", {}):
        with pytest.raises(K.KeyError_):
            K.create(conn, co, "x", bad, now=NOW)
    assert K.create(conn, co, "x", "read,write", now=NOW)["scopes"] == ["read", "write"]
    assert K.create(conn, co, "x", ["read", "read"], now=NOW)["scopes"] == ["read"]


def test_demoted_admin_key_loses_admin_scope(conn, users):
    _, ad = users
    made = K.create(conn, ad, "x", ["read", "admin"], now=NOW)
    conn.execute("UPDATE App_User SET role = 'company' WHERE user_id = ?", (ad["user_id"],))
    conn.commit()
    krow, user = K.authenticate(conn, made["key"], now=NOW)
    assert K.effective_scopes(krow, user) == {"read"}


@pytest.mark.parametrize("rate,ok", [(1, True), (600, True), (0, False), (601, False), (-5, False), (1.5, False), (True, False), ("60", False), (None, False)])
def test_rate_bounds_for_companies(conn, users, rate, ok):
    if ok:
        assert K.create(conn, users[0], "x", ["read"], rate_per_min=rate, now=NOW)["rate_per_min"] == rate
    else:
        with pytest.raises(K.KeyError_):
            K.create(conn, users[0], "x", ["read"], rate_per_min=rate, now=NOW)


def test_admins_may_have_higher_rates(conn, users):
    assert K.create(conn, users[1], "x", ["read"], rate_per_min=6000, now=NOW)["rate_per_min"] == 6000
    with pytest.raises(K.KeyError_):
        K.create(conn, users[1], "x", ["read"], rate_per_min=6001, now=NOW)


@pytest.mark.parametrize("ttl,ok", [(1, True), (365, True), (0, False), (366, False), (-1, False), (1.5, False), (True, False), ("7", False)])
def test_ttl_bounds(conn, users, ttl, ok):
    if ok:
        assert K.create(conn, users[0], "x", ["read"], ttl_days=ttl, now=NOW)["expires_at"] == NOW + ttl * 86400
    else:
        with pytest.raises(K.KeyError_):
            K.create(conn, users[0], "x", ["read"], ttl_days=ttl, now=NOW)


def test_name_is_cleaned_and_bounded(conn, users):
    n = K.create(conn, users[0], "  my   <b>key</b> \n", ["read"], now=NOW)["name"]
    assert n == "my bkey/b"
    for bad in ("", "   ", "x" * 61, None, 5, "<>"):
        with pytest.raises(K.KeyError_):
            K.create(conn, users[0], bad, ["read"], now=NOW)
    assert K.create(conn, users[0], "x" * 60, ["read"], now=NOW)


def test_active_key_limit_counts_only_active_keys(conn, users):
    co = users[0]
    made = [K.create(conn, co, f"k{i}", ["read"], now=NOW) for i in range(K.MAX_ACTIVE_KEYS)]
    with pytest.raises(K.KeyError_, match="active"):
        K.create(conn, co, "one more", ["read"], now=NOW)
    K.revoke(conn, made[0]["key_id"], co["user_id"])
    assert K.create(conn, co, "fits now", ["read"], now=NOW)
    K.create(conn, users[1], "other user unaffected", ["read"], now=NOW)
    short = K.create(conn, users[1], "short", ["read"], ttl_days=1, now=NOW)
    assert short and K.create(conn, users[1], "after expiry", ["read"], now=NOW + 2 * 86400)


def test_listing_never_contains_secrets_and_reports_status(conn, users):
    co = users[0]
    a = K.create(conn, co, "a", ["read"], ttl_days=1, now=NOW)
    b = K.create(conn, co, "b", ["read"], now=NOW)
    K.revoke(conn, b["key_id"], co["user_id"])
    out = K.list_for(conn, co["user_id"], now=NOW + 2 * 86400)
    assert {r["name"]: r["status"] for r in out} == {"a": "expired", "b": "revoked"}
    assert a["key"] not in str(out) and all("secret" not in k and "hash" not in k for r in out for k in r)
    assert K.list_for(conn, users[1]["user_id"]) == []


def test_touch_updates_at_most_once_a_minute(conn, users):
    made = K.create(conn, users[0], "x", ["read"], now=NOW)
    K.touch(conn, made["key_id"], NOW)
    first = conn.execute("SELECT last_used_at FROM Api_Key WHERE key_id = ?", (made["key_id"],)).fetchone()[0]
    assert first is not None
    K.touch(conn, made["key_id"], NOW + 30)
    assert conn.execute("SELECT last_used_at FROM Api_Key WHERE key_id = ?", (made["key_id"],)).fetchone()[0] == first
    K.touch(conn, made["key_id"], NOW + 61)
    assert conn.execute("SELECT last_used_at FROM Api_Key WHERE key_id = ?", (made["key_id"],)).fetchone()[0] != first


# ------------------------------------------------------------------------------------------------ rate limiter
def test_burst_then_refill(conn):
    d = [R.take(conn, "b", 5, 1.0, now=NOW) for _ in range(5)]
    assert all(x.allowed for x in d) and [x.remaining for x in d] == [4, 3, 2, 1, 0]
    nope = R.take(conn, "b", 5, 1.0, now=NOW)
    assert not nope.allowed and nope.retry_after == 1 and nope.remaining == 0 and nope.limit == 5
    assert R.take(conn, "b", 5, 1.0, now=NOW + 1).allowed                      # one token came back
    assert not R.take(conn, "b", 5, 1.0, now=NOW + 1).allowed


def test_refill_is_capped_at_capacity(conn):
    for _ in range(5):
        R.take(conn, "c", 5, 1.0, now=NOW)
    d = R.take(conn, "c", 5, 1.0, now=NOW + 10_000)
    assert d.allowed and d.remaining == 4


def test_retry_after_and_reset(conn):
    for _ in range(4):
        R.take(conn, "r", 4, 0.5, now=NOW)
    d = R.take(conn, "r", 4, 0.5, now=NOW)
    assert not d.allowed and d.retry_after == 2 and d.reset == 8
    assert R.take(conn, "r", 4, 0.5, cost=3, now=NOW + 2).allowed is False and R.take(conn, "r", 4, 0.5, cost=1, now=NOW + 2).allowed


def test_buckets_are_independent(conn):
    for _ in range(3):
        R.take(conn, "one", 3, 0.1, now=NOW)
    assert not R.take(conn, "one", 3, 0.1, now=NOW).allowed and R.take(conn, "two", 3, 0.1, now=NOW).allowed


def test_clock_going_backwards_does_not_mint_tokens(conn):
    for _ in range(3):
        R.take(conn, "t", 3, 1.0, now=NOW)
    assert not R.take(conn, "t", 3, 1.0, now=NOW - 100).allowed


@pytest.mark.parametrize("cap,refill,cost", [(0, 1, 1), (0.5, 1, 1), (5, 0, 1), (5, -1, 1), (5, 1, 0), (5, 1, -1)])
def test_invalid_parameters_are_rejected(conn, cap, refill, cost):
    with pytest.raises(ValueError):
        R.take(conn, "x", cap, refill, cost=cost, now=NOW)


def test_peek_does_not_spend(conn):
    for _ in range(2):
        R.take(conn, "p", 3, 1.0, now=NOW)
    assert R.peek(conn, "p", 3, 1.0, now=NOW) == pytest.approx(1.0) and R.peek(conn, "p", 3, 1.0, now=NOW) == pytest.approx(1.0)
    assert R.peek(conn, "never", 3, 1.0, now=NOW) == 3 and R.peek(conn, "p", 3, 1.0, now=NOW + 50) == 3


def test_two_connections_cannot_both_spend_the_last_token(db_path):
    a, b = connect(db_path), connect(db_path)
    try:
        R.take(a, "race", 1, 0.001, now=NOW)                                   # spend the only token
        assert not R.take(b, "race", 1, 0.001, now=NOW).allowed
    finally:
        a.close(); b.close()


def test_locked_database_fails_closed(db_path):
    holder, other = connect(db_path), dialect.connect(db_path, timeout=0.05)
    try:
        holder.begin_write("ratelimit:locked")             # the limiter locks per bucket
        d = R.take(other, "locked", 5, 1.0, now=NOW)
        assert not d.allowed and d.retry_after >= 1
    finally:
        holder.rollback(); holder.close(); other.close()


def test_purge_removes_only_idle_buckets(conn):
    R.take(conn, "old", 3, 1.0, now=NOW - 200_000)
    R.take(conn, "new", 3, 1.0, now=NOW)
    assert R.purge(conn, 86400, now=NOW) == 1
    assert [r[0] for r in conn.execute("SELECT bucket FROM Rate_Bucket")] == ["new"]
