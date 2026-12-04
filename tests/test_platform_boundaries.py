"""Boundary and exact-value tests added after mutation testing of tokens / ratelimit / apikeys."""
import pytest

from app.db import connect
from app.platform import apikeys as K
from app.platform import ratelimit as R
from app.platform import tokens as T

NOW = 1_800_000_000.0
SECRET = b"s" * 40


@pytest.fixture
def conn(db_path):
    c = connect(db_path)
    yield c
    c.close()


@pytest.fixture
def company(conn):
    from app.auth import create_user
    est = conn.execute("SELECT est_id FROM Establishment ORDER BY est_id LIMIT 1").fetchone()[0]
    uid = create_user(conn, "bndco", "password123", "company", est)
    conn.commit()
    return conn.execute("SELECT * FROM App_User WHERE user_id = ?", (uid,)).fetchone()


def test_take_exact_retry_and_reset(conn):
    d = R.take(conn, "b1", 4, 2.0, cost=1.0, now=NOW)
    assert (d.allowed, d.limit, d.remaining, d.retry_after, d.reset) == (True, 4, 3, 0, 1)
    for _ in range(3):
        R.take(conn, "b1", 4, 2.0, now=NOW)
    d = R.take(conn, "b1", 4, 2.0, now=NOW)            # empty bucket: need 1 token at 2/s -> 0.5s -> ceil 1
    assert (d.allowed, d.remaining, d.retry_after, d.reset) == (False, 0, 1, 2)
    d = R.take(conn, "b1", 4, 0.25, cost=2.0, now=NOW)  # slower refill: 2 tokens / 0.25 = 8s ; full in 4/0.25 = 16s
    assert (d.allowed, d.retry_after, d.reset) == (False, 8, 16)


def test_take_rejects_bad_parameters(conn):
    for cap, rate, cost in ((0.5, 1, 1), (4, 0, 1), (4, -1, 1), (4, 1, 0), (4, 1, -1)):
        with pytest.raises(ValueError):
            R.take(conn, "bad", cap, rate, cost=cost, now=NOW)
    assert R.take(conn, "ok", 1, 0.001, cost=1, now=NOW).allowed       # capacity 1 / tiny refill / cost 1 is legal


def test_take_refills_by_elapsed_time_only(conn):
    for _ in range(4):
        R.take(conn, "b2", 4, 1.0, now=NOW)
    assert R.take(conn, "b2", 4, 1.0, now=NOW).allowed is False
    assert R.take(conn, "b2", 4, 1.0, now=NOW + 2).allowed is True     # two seconds -> two tokens
    assert R.take(conn, "b2", 4, 1.0, now=NOW + 2).allowed is True
    assert R.take(conn, "b2", 4, 1.0, now=NOW + 2).allowed is False
    assert R.take(conn, "b2", 4, 1.0, now=NOW - 500).allowed is False  # a clock that goes backwards never adds tokens


def test_peek_matches_take_and_spends_nothing(conn):
    assert R.peek(conn, "p", 5, 1.0, now=NOW) == 5
    for _ in range(5):
        R.take(conn, "p", 5, 1.0, now=NOW)
    assert R.peek(conn, "p", 5, 1.0, now=NOW) == pytest.approx(0)
    assert R.peek(conn, "p", 5, 1.0, now=NOW + 3) == pytest.approx(3)
    assert R.peek(conn, "p", 5, 1.0, now=NOW + 3) == pytest.approx(3)  # peeking twice changes nothing
    assert R.peek(conn, "p", 5, 1.0, now=NOW + 100) == 5               # capped at capacity
    assert R.peek(conn, "p", 5, 1.0, now=NOW - 100) == pytest.approx(0)  # backwards clock adds nothing


def test_purge_default_age_is_one_day(conn):
    R.take(conn, "old", 5, 1.0, now=NOW)
    R.take(conn, "young", 5, 1.0, now=NOW + 86400 - 10)
    R.purge(conn, now=NOW + 86400 + 5)
    left = {r[0] for r in conn.execute("SELECT bucket FROM Rate_Bucket")}
    assert "old" not in left and "young" in left


def _token_of_size(n):
    lo = len(T.issue(SECRET, {"sub": "1", "pad": ""}, now=NOW))
    tok = T.issue(SECRET, {"sub": "1", "pad": "x" * (n - lo)}, now=NOW)
    assert len(tok) == n                                # base64 of ascii: bytes == chars
    return tok


def test_token_size_limit_is_exactly_4096_bytes():
    assert T.MAX_TOKEN_BYTES == 4096
    lo = len(T.issue(SECRET, {"sub": "1", "pad": ""}, now=NOW))
    # base64 grows 4/3: find pads that give exactly 4096 and 4097 characters
    sizes = {}
    for pad in range(0, 4000):
        sizes.setdefault(len(T.issue(SECRET, {"sub": "1", "pad": "x" * pad}, now=NOW)), pad)
    at, over = sizes[4096], sizes[4097] if 4097 in sizes else sizes[4098]
    T.verify(T.issue(SECRET, {"sub": "1", "pad": "x" * at}, now=NOW), [SECRET], now=NOW)   # exactly at the limit: accepted
    with pytest.raises(T.TokenError):
        T.verify(T.issue(SECRET, {"sub": "1", "pad": "x" * over}, now=NOW), [SECRET], now=NOW)


def test_b64d_rejects_each_class_of_bad_input():
    for bad in ("ab+c", "ab/c", "ab=c", "ab c", "é", "ab\n", 5, None):
        with pytest.raises(T.TokenError):
            T.b64d(bad)
    assert T.b64d("YWJj") == b"abc"
    assert T.b64d("YWI") == b"ab"                      # unpadded input is accepted
    assert T.b64d("") == b""


def test_key_length_limit_and_expiry_boundary(conn, company):
    made = K.create(conn, company, "edge", ["read"], ttl_days=1, now=NOW)
    key = made["key"]
    assert len(key) < 100
    krow, _ = K.authenticate(conn, key, now=NOW + 86400 - 1)
    assert krow["key_id"] == made["key_id"]
    with pytest.raises(K.AuthFailed):
        K.authenticate(conn, key, now=NOW + 86400)      # expires_at itself is already expired
    with pytest.raises(K.AuthFailed):
        K.authenticate(conn, key + "x" * 60, now=NOW)  # over-long keys never reach the database
    row = conn.execute("SELECT * FROM Api_Key WHERE key_id = ?", (made["key_id"],)).fetchone()
    assert K.public_view(row, now=NOW + 86400 - 1)["status"] == "active"
    assert K.public_view(row, now=NOW + 86400)["status"] == "expired"


def test_active_key_cap_and_touch_interval(conn, company):
    for i in range(K.MAX_ACTIVE_KEYS):
        K.create(conn, company, f"k{i}", ["read"], now=NOW)
    with pytest.raises(K.KeyError_):
        K.create(conn, company, "one-too-many", ["read"], now=NOW)
    assert K.MAX_ACTIVE_KEYS == 10 and K.TOUCH_EVERY == 60
    made = K.list_for(conn, company["user_id"])[0]
    kid = made["key_id"]
    K.touch(conn, kid, now=NOW + 1000)
    first = conn.execute("SELECT last_used_at FROM Api_Key WHERE key_id = ?", (kid,)).fetchone()[0]
    K.touch(conn, kid, now=NOW + 1059)                   # inside the window: no write
    assert conn.execute("SELECT last_used_at FROM Api_Key WHERE key_id = ?", (kid,)).fetchone()[0] == first
    K.touch(conn, kid, now=NOW + 1061)                   # just past the window: written
    assert conn.execute("SELECT strftime('%s', last_used_at) FROM Api_Key WHERE key_id = ?", (kid,)).fetchone()[0] == str(int(NOW + 1061))


def test_rate_and_ttl_limits(conn, company):
    assert K.create(conn, company, "r600", ["read"], rate_per_min=600, now=NOW)["key_id"]
    with pytest.raises(K.KeyError_):
        K.create(conn, company, "r601", ["read"], rate_per_min=601, now=NOW)
    assert K.create(conn, company, "t365", ["read"], ttl_days=365, now=NOW)["key_id"]
    with pytest.raises(K.KeyError_):
        K.create(conn, company, "t366", ["read"], ttl_days=366, now=NOW)
