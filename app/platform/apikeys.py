"""API keys: `cx_<8 hex prefix>_<43 url-safe chars>`.

  * Only SHA-256(key) is stored. The key has 256 bits of randomness, so a fast hash is the right tool (a slow password
    hash protects low-entropy secrets); the prefix is public and only selects the row.
  * A key acts as its user and can never do more: scopes must be a subset of what the user's role allows, and the user's
    role and establishment are re-read from the database on every request.
  * Keys can expire and be revoked; revocation applies to the very next request (no caching).
  * Unknown prefix and wrong secret are indistinguishable to the caller (same error, one hash comparison either way).
"""
import hashlib
import hmac
import re
import secrets
import time

KEY_RE = re.compile(r"^cx_([0-9a-f]{8})_([A-Za-z0-9_-]{43})$")
SCOPES = ("read", "write", "agent", "admin")
ROLE_SCOPES = {"company": {"read", "write", "agent"}, "admin": set(SCOPES)}
MAX_ACTIVE_KEYS = 10
MAX_RATE = {"company": 600, "admin": 6000}
TOUCH_EVERY = 60           # seconds: last_used_at is refreshed at most this often, so reads don't become writes
_DUMMY = hashlib.sha256(b"carbonx-dummy").hexdigest()


class KeyError_(Exception):
    """Raised for invalid requests to create/revoke keys; the message is safe to show."""


class AuthFailed(Exception):
    """Authentication failed. Deliberately says nothing about why."""


def _hash(key):
    return hashlib.sha256(key.encode("ascii")).hexdigest()


def generate():
    prefix = secrets.token_hex(4)
    key = f"cx_{prefix}_{secrets.token_urlsafe(32)}"
    assert KEY_RE.match(key), key
    return key, prefix, _hash(key)


def clean_name(name):
    if not isinstance(name, str):
        raise KeyError_("name must be text")
    name = " ".join("".join(c for c in name if c.isprintable() and c not in "<>&\"'`").split())
    if not 1 <= len(name) <= 60:
        raise KeyError_("name must be 1-60 characters")
    return name


def check_scopes(role, scopes):
    if isinstance(scopes, str):
        scopes = [s for s in scopes.split(",") if s]
    if not isinstance(scopes, (list, tuple, set)) or not scopes:
        raise KeyError_("choose at least one scope")
    out = []
    for s in scopes:
        if s not in SCOPES:
            raise KeyError_(f"unknown scope '{str(s)[:20]}'")
        if s not in ROLE_SCOPES.get(role, set()):
            raise KeyError_(f"your account cannot create a key with the '{s}' scope")
        if s not in out:
            out.append(s)
    return [s for s in SCOPES if s in out]


def create(conn, user, name, scopes, rate_per_min=60, ttl_days=None, now=None):
    """Returns {"key": <shown once>, "key_id", "prefix", "scopes", ...}. Commits."""
    now = time.time() if now is None else now
    name, scopes = clean_name(name), check_scopes(user["role"], scopes)
    if isinstance(rate_per_min, bool) or not isinstance(rate_per_min, int) or not 1 <= rate_per_min <= MAX_RATE.get(user["role"], 60):
        raise KeyError_(f"rate_per_min must be a whole number between 1 and {MAX_RATE.get(user['role'], 60)}")
    expires = None
    if ttl_days is not None:
        if isinstance(ttl_days, bool) or not isinstance(ttl_days, int) or not 1 <= ttl_days <= 365:
            raise KeyError_("ttl_days must be between 1 and 365")
        expires = now + ttl_days * 86400
    active = conn.execute("SELECT COUNT(*) FROM Api_Key WHERE user_id = ? AND revoked_at IS NULL AND (expires_at IS NULL OR expires_at > ?)",
                          (user["user_id"], now)).fetchone()[0]
    if active >= MAX_ACTIVE_KEYS:
        raise KeyError_(f"you already have {MAX_ACTIVE_KEYS} active keys; revoke one first")
    key, prefix, digest = generate()
    cur = conn.execute("INSERT INTO Api_Key (user_id, name, prefix, secret_hash, scopes, rate_per_min, expires_at) VALUES (?,?,?,?,?,?,?)",
                       (user["user_id"], name, prefix, digest, ",".join(scopes), rate_per_min, expires))
    conn.commit()
    return {"key": key, "key_id": cur.lastrowid, "prefix": prefix, "name": name, "scopes": scopes, "rate_per_min": rate_per_min, "expires_at": expires}


def _row(conn, key_id):
    return conn.execute("SELECT * FROM Api_Key WHERE key_id = ?", (key_id,)).fetchone()


def authenticate(conn, key, now=None):
    """-> (key_row, user_row). Raises AuthFailed. Never reveals whether the prefix, secret, expiry or user was the problem."""
    now = time.time() if now is None else now
    m = KEY_RE.match(key) if isinstance(key, str) and len(key) < 100 else None
    row = conn.execute("SELECT * FROM Api_Key WHERE prefix = ?", (m.group(1),)).fetchone() if m else None
    expected = row["secret_hash"] if row else _DUMMY
    given = _hash(key) if m else _hash("x")
    match = hmac.compare_digest(expected, given)
    if not (m and row and match):
        raise AuthFailed()
    if row["revoked_at"] is not None or (row["expires_at"] is not None and now >= row["expires_at"]):
        raise AuthFailed()
    user = conn.execute("SELECT * FROM App_User WHERE user_id = ?", (row["user_id"],)).fetchone()
    if user is None:
        raise AuthFailed()
    return row, user


def touch(conn, key_id, now=None):
    now = time.time() if now is None else now
    r = conn.execute("SELECT last_used_at FROM Api_Key WHERE key_id = ? AND (last_used_at IS NULL OR strftime('%s', last_used_at) < ?)",
                     (key_id, str(int(now - TOUCH_EVERY)))).fetchone()
    if r is not None:
        conn.execute("UPDATE Api_Key SET last_used_at = datetime(?, 'unixepoch') WHERE key_id = ?", (int(now), key_id))
        conn.commit()


def scopes_of(row):
    return {s for s in row["scopes"].split(",") if s in SCOPES}


def effective_scopes(key_row, user_row):
    """What the key may do right now: its scopes, cut down to what the user's CURRENT role allows."""
    return scopes_of(key_row) & ROLE_SCOPES.get(user_row["role"], set())


def revoke(conn, key_id, user_id=None):
    """Revoke a key. If user_id is given, only that user's key can be revoked (anything else looks like 'not found')."""
    sql, args = "UPDATE Api_Key SET revoked_at = CURRENT_TIMESTAMP WHERE key_id = ? AND revoked_at IS NULL", [key_id]
    if user_id is not None:
        sql, args = sql + " AND user_id = ?", args + [user_id]
    n = conn.execute(sql, args).rowcount
    conn.commit()
    if n != 1:
        raise KeyError_("key not found")


def public_view(row, now=None):
    now = time.time() if now is None else now
    status = "revoked" if row["revoked_at"] else "expired" if row["expires_at"] is not None and now >= row["expires_at"] else "active"
    return {"key_id": row["key_id"], "name": row["name"], "prefix": f"cx_{row['prefix']}_…", "scopes": sorted(scopes_of(row)),
            "rate_per_min": row["rate_per_min"], "status": status, "created_at": row["created_at"], "last_used_at": row["last_used_at"],
            "expires_at": row["expires_at"]}


def list_for(conn, user_id, now=None):
    return [public_view(r, now) for r in conn.execute("SELECT * FROM Api_Key WHERE user_id = ? ORDER BY key_id DESC", (user_id,))]
