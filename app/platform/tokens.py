"""HS256 JSON Web Tokens, written from scratch (RFC 7519 / RFC 7515) so every check is visible.

Rules this implementation enforces (each is a classic JWT vulnerability if skipped):
  * the algorithm is pinned: a token whose header says anything but HS256 is rejected (no "none", no RS/HS confusion);
  * the signature is compared in constant time and checked BEFORE any claim is trusted;
  * exp, nbf, iss and aud are required and checked; a small clock-skew leeway is explicit;
  * header and payload must be JSON objects, base64url without padding, and the token is size-capped;
  * "crit" headers are rejected because we implement no extensions.
Tokens only identify a key and a user; the server re-reads role, establishment and revocation from the database on every request.
"""
import base64
import hashlib
import hmac
import json
import time
import uuid

ALG = "HS256"
MAX_TOKEN_BYTES = 4096


class TokenError(Exception):
    """The token is not acceptable. The message is safe to show; it never says which secret failed."""


def b64e(raw):
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def b64d(text):
    if not isinstance(text, str) or not text.isascii() or any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_" for c in text):
        raise TokenError("malformed token")
    try:
        return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except Exception:
        raise TokenError("malformed token")


def _dumps(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("utf-8")


def _sign(secret, signing_input):
    return hmac.new(secret, signing_input, hashlib.sha256).digest()


def derive_secret(app_secret, purpose="carbonx-jwt-v1"):
    """A signing key separate from the session key, so a leaked token key cannot forge sessions and vice versa."""
    key = app_secret.encode("utf-8") if isinstance(app_secret, str) else app_secret
    return hmac.new(key, purpose.encode("utf-8"), hashlib.sha256).digest()


def issue(secret, claims, ttl=900, issuer="carbonx", audience="carbonx-api", now=None):
    now = int(time.time() if now is None else now)
    if not isinstance(ttl, int) or isinstance(ttl, bool) or not 1 <= ttl <= 86400:
        raise ValueError("ttl must be between 1 second and 24 hours")
    body = dict(claims)
    for reserved in ("iat", "nbf", "exp", "iss", "aud", "jti"):
        body.pop(reserved, None)
    body.update(iat=now, nbf=now, exp=now + ttl, iss=issuer, aud=audience, jti=uuid.uuid4().hex)
    head = b64e(_dumps({"alg": ALG, "typ": "JWT"}))
    payload = b64e(_dumps(body))
    signing_input = f"{head}.{payload}".encode("ascii")
    return f"{head}.{payload}.{b64e(_sign(secret, signing_input))}"


def verify(token, secrets, issuer="carbonx", audience="carbonx-api", now=None, leeway=5):
    """Return the claims or raise TokenError. `secrets` is the current key followed by any previous keys still accepted."""
    if not isinstance(token, str) or len(token.encode("utf-8", "ignore")) > MAX_TOKEN_BYTES:
        raise TokenError("malformed token")
    parts = token.split(".")
    if len(parts) != 3 or not all(parts):
        raise TokenError("malformed token")
    head_raw, payload_raw, sig_raw = parts
    try:
        header = json.loads(b64d(head_raw))
    except (ValueError, UnicodeDecodeError):
        raise TokenError("malformed token")
    if not isinstance(header, dict) or header.get("alg") != ALG or "crit" in header or header.get("typ", "JWT") != "JWT":
        raise TokenError("unsupported token type")
    signature = b64d(sig_raw)
    signing_input = f"{head_raw}.{payload_raw}".encode("ascii")
    if isinstance(secrets, (bytes, bytearray)):
        secrets = [bytes(secrets)]
    good = False
    for s in secrets:                                      # check every key without stopping early
        good |= hmac.compare_digest(_sign(s, signing_input), signature)
    if not good:
        raise TokenError("invalid signature")
    try:
        claims = json.loads(b64d(payload_raw))
    except (ValueError, UnicodeDecodeError):
        raise TokenError("malformed token")
    if not isinstance(claims, dict):
        raise TokenError("malformed token")
    now = time.time() if now is None else now
    for name in ("exp", "nbf", "iat"):
        v = claims.get(name)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TokenError(f"missing or invalid '{name}'")
    if now > claims["exp"] + leeway:
        raise TokenError("token expired")
    if now < claims["nbf"] - leeway:
        raise TokenError("token not yet valid")
    if claims.get("iss") != issuer:
        raise TokenError("wrong issuer")
    aud = claims.get("aud")
    if aud != audience and not (isinstance(aud, list) and audience in aud):
        raise TokenError("wrong audience")
    return claims
