"""Request gateway for /api/: who is calling, what the credential may do, and how fast.

Order of work for every /api/ request:
  1. If an explicit credential header is present, it is the ONLY identity considered (a session cookie is ignored). A bad
     credential is a 401 - there is no fall-through to the session.
  2. Credential failures are rate limited per IP (checked BEFORE verifying, so guessing keys is throttled even for a
     correct guess after the budget is spent).
  3. Scopes: GET/HEAD need `read`, other methods `write`; the agent endpoint needs `agent`; administrator endpoints
     additionally need `admin` (checked in api_admin_required). A key's scopes are cut down to what the user's CURRENT
     role allows.
  4. Token-bucket rate limit per key (or per user session, or per IP when anonymous), with standard headers.
Non-API paths never accept API credentials.
"""
import time

from flask import g, jsonify, request

from ..db import get_db
from . import apikeys, ratelimit, tokens

ANON_LIMIT = (60, 1.0)               # burst, refill/sec per IP
SESSION_LIMIT = (300, 5.0)           # per signed-in browser user
AUTH_FAIL_LIMIT = (10, 10 / 60.0)    # failed credential attempts per IP: 10 burst, then 1 per 6 s
TOKEN_PATH = "/api/v1/auth/token"
AGENT_PATH = "/api/v1/agent/ask"


def _err(msg, status, headers=None):
    r = jsonify(error=msg)
    r.status_code = status
    for k, v in (headers or {}).items():
        r.headers[k] = v
    return r


def _credential():
    """-> (kind, value) or (None, None). kind is 'jwt' or 'key'."""
    h = request.headers.get("Authorization", "")
    if h.startswith("Bearer "):
        v = h[7:].strip()
        return ("key", v) if v.startswith("cx_") else ("jwt", v)
    k = request.headers.get("X-API-Key")
    return ("key", k.strip()) if k else (None, None)


def _jwt_secrets(app):
    base = app.config["SECRET_KEY"]
    return [tokens.derive_secret(base)] + [tokens.derive_secret(x) for x in app.config.get("PREVIOUS_SECRET_KEYS", [])]


def authenticate_request(app):
    g.auth, g.rate = None, None
    if not request.path.startswith("/api/"):
        if request.headers.get("X-API-Key") or request.headers.get("Authorization", "").startswith("Bearer "):
            return _err("API credentials are only accepted on /api/ endpoints", 401)
        return None
    clock = app.config.get("CLOCK", time.time)
    now = clock()
    enabled = app.config.get("RATE_LIMIT_ENABLED", True)
    ip = request.remote_addr or "unknown"
    conn = get_db()
    try:
        kind, value = _credential()
        if kind:
            if enabled and ratelimit.peek(conn, f"authfail:{ip}", *AUTH_FAIL_LIMIT, now=now) < 1:
                return _err("too many failed authentication attempts", 429, {"Retry-After": "10"})
            try:
                if kind == "jwt":
                    try:
                        claims = tokens.verify(value, _jwt_secrets(app), now=now)
                        key_id = int(claims["kid"])
                    except (tokens.TokenError, KeyError, TypeError, ValueError):
                        raise apikeys.AuthFailed()
                    krow = conn.execute("SELECT * FROM Api_Key WHERE key_id = ?", (key_id,)).fetchone()
                    if krow is None or krow["revoked_at"] is not None or (krow["expires_at"] is not None and now >= krow["expires_at"]) or krow["user_id"] != claims.get("sub"):
                        raise apikeys.AuthFailed()
                    user = conn.execute("SELECT * FROM App_User WHERE user_id = ?", (krow["user_id"],)).fetchone()
                    if user is None:
                        raise apikeys.AuthFailed()
                    scopes = apikeys.effective_scopes(krow, user)
                    if isinstance(claims.get("scp"), list):
                        scopes &= set(claims["scp"])                     # a token can only narrow its key's scopes
                else:
                    krow, user = apikeys.authenticate(conn, value, now=now)
                    scopes = apikeys.effective_scopes(krow, user)
            except apikeys.AuthFailed:
                if enabled:
                    ratelimit.take(conn, f"authfail:{ip}", *AUTH_FAIL_LIMIT, now=now)
                g.user = None
                return _err("invalid or expired credentials", 401, {"WWW-Authenticate": "Bearer"})
            g.user = user
            g.auth = {"method": "jwt" if kind == "jwt" else "key", "key_id": krow["key_id"], "scopes": scopes}
            apikeys.touch(conn, krow["key_id"], now)
            need = None if request.path == TOKEN_PATH else "agent" if request.path == AGENT_PATH else "read" if request.method in ("GET", "HEAD", "OPTIONS") else "write"
            if need and need not in scopes:
                return _err(f"this credential does not have the '{need}' scope", 403)
            limit, refill, bucket = krow["rate_per_min"], krow["rate_per_min"] / 60.0, f"key:{krow['key_id']}"
        elif g.user is not None:
            (limit, refill), bucket = SESSION_LIMIT, f"user:{g.user['user_id']}"
        else:
            (limit, refill), bucket = ANON_LIMIT, f"ip:{ip}"
        if enabled:
            d = ratelimit.take(conn, bucket, limit, refill, now=now)
            g.rate = d
            if not d.allowed:
                return _err("rate limit exceeded", 429, {"Retry-After": str(max(1, d.retry_after)), "X-RateLimit-Limit": str(d.limit),
                                                          "X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(d.reset)})
    finally:
        conn.close()
    return None


def add_rate_headers(resp):
    d = g.get("rate")
    if d is not None and "X-RateLimit-Limit" not in resp.headers:
        resp.headers["X-RateLimit-Limit"] = str(d.limit)
        resp.headers["X-RateLimit-Remaining"] = str(d.remaining)
        resp.headers["X-RateLimit-Reset"] = str(d.reset)
    return resp


def init_gateway(app):
    app.before_request(lambda: authenticate_request(app))
    app.after_request(add_rate_headers)
