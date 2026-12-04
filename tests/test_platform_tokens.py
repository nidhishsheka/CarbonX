"""JWT implementation: every classic attack, plus boundaries."""
import base64
import hashlib
import hmac
import json

import pytest

from app.platform import tokens as T

S = b"k" * 32
NOW = 1_800_000_000


def b64(obj):
    raw = obj if isinstance(obj, bytes) else json.dumps(obj, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def forge(header, payload, secret=S, sign=True):
    h, p = b64(header), b64(payload)
    sig = base64.urlsafe_b64encode(hmac.new(secret, f"{h}.{p}".encode(), hashlib.sha256).digest()).rstrip(b"=").decode() if sign else "AAAA"
    return f"{h}.{p}.{sig}"


GOOD = dict(iat=NOW, nbf=NOW, exp=NOW + 600, iss="carbonx", aud="carbonx-api", sub=7)
HEAD = {"alg": "HS256", "typ": "JWT"}


def test_round_trip_and_standard_claims():
    tok = T.issue(S, {"sub": 7, "kid": 3}, ttl=600, now=NOW)
    c = T.verify(tok, [S], now=NOW + 1)
    assert c["sub"] == 7 and c["kid"] == 3 and c["exp"] == NOW + 600 and c["iat"] == NOW and c["nbf"] == NOW and c["iss"] == "carbonx" and c["aud"] == "carbonx-api" and len(c["jti"]) == 32


def test_matches_an_independent_hmac_computation():
    tok = T.issue(S, {"sub": 1}, now=NOW)
    h, p, s = tok.split(".")
    assert s == base64.urlsafe_b64encode(hmac.new(S, f"{h}.{p}".encode(), hashlib.sha256).digest()).rstrip(b"=").decode()
    assert json.loads(base64.urlsafe_b64decode(h + "==")) == {"alg": "HS256", "typ": "JWT"}


def test_valid_hand_made_token_is_accepted():
    assert T.verify(forge(HEAD, GOOD), [S], now=NOW)["sub"] == 7


def test_caller_cannot_override_reserved_claims():
    tok = T.issue(S, {"exp": 1, "iss": "evil", "aud": "x", "iat": 5, "nbf": 5, "jti": "mine", "sub": 2}, now=NOW)
    c = T.verify(tok, [S], now=NOW)
    assert c["exp"] == NOW + 900 and c["iss"] == "carbonx" and c["jti"] != "mine" and c["sub"] == 2


@pytest.mark.parametrize("ttl", [0, -1, 86401, 1.5, True, "60", None])
def test_ttl_bounds(ttl):
    with pytest.raises(ValueError):
        T.issue(S, {}, ttl=ttl, now=NOW)


def test_ttl_limits_are_inclusive():
    assert T.verify(T.issue(S, {}, ttl=1, now=NOW), [S], now=NOW)["exp"] == NOW + 1
    assert T.verify(T.issue(S, {}, ttl=86400, now=NOW), [S], now=NOW)["exp"] == NOW + 86400


def test_tampered_payload_is_rejected():
    h, p, s = T.issue(S, {"sub": 1}, now=NOW).split(".")
    evil = b64({**json.loads(base64.urlsafe_b64decode(p + "==")), "sub": 99})
    with pytest.raises(T.TokenError, match="signature"):
        T.verify(f"{h}.{evil}.{s}", [S], now=NOW)


def test_wrong_key_and_truncated_signature():
    tok = T.issue(S, {}, now=NOW)
    with pytest.raises(T.TokenError, match="signature"):
        T.verify(tok, [b"x" * 32], now=NOW)
    with pytest.raises(T.TokenError):
        T.verify(tok[:-2], [S], now=NOW)


@pytest.mark.parametrize("alg", ["none", "None", "NONE", "HS384", "HS512", "RS256", "ES256", "", None, 5])
def test_algorithm_is_pinned(alg):
    for sign in (True, False):
        with pytest.raises(T.TokenError):
            T.verify(forge({"alg": alg, "typ": "JWT"}, GOOD, sign=sign), [S], now=NOW)


def test_unsigned_token_with_empty_signature_is_rejected():
    h, p = b64({"alg": "none", "typ": "JWT"}), b64(GOOD)
    with pytest.raises(T.TokenError):
        T.verify(f"{h}.{p}.", [S], now=NOW)


def test_crit_header_and_wrong_typ_rejected():
    with pytest.raises(T.TokenError):
        T.verify(forge({**HEAD, "crit": ["exp"]}, GOOD), [S], now=NOW)
    with pytest.raises(T.TokenError):
        T.verify(forge({"alg": "HS256", "typ": "JWE"}, GOOD), [S], now=NOW)


def test_expiry_and_leeway_boundaries():
    tok = forge(HEAD, GOOD)
    assert T.verify(tok, [S], now=NOW + 600 + 5)                      # exactly at exp + leeway: still ok
    with pytest.raises(T.TokenError, match="expired"):
        T.verify(tok, [S], now=NOW + 600 + 5.01)
    assert T.verify(tok, [S], now=NOW + 600, leeway=0)
    with pytest.raises(T.TokenError, match="expired"):
        T.verify(tok, [S], now=NOW + 601, leeway=0)


def test_not_before_boundary():
    tok = forge(HEAD, {**GOOD, "nbf": NOW + 100})
    assert T.verify(tok, [S], now=NOW + 95)
    with pytest.raises(T.TokenError, match="not yet"):
        T.verify(tok, [S], now=NOW + 94.9)


@pytest.mark.parametrize("field", ["exp", "nbf", "iat"])
@pytest.mark.parametrize("bad", ["soon", True, None, [1]])
def test_time_claims_must_be_numbers(field, bad):
    with pytest.raises(T.TokenError, match=field):
        T.verify(forge(HEAD, {**GOOD, field: bad}), [S], now=NOW)


def test_missing_time_claims():
    for field in ("exp", "nbf", "iat"):
        p = {k: v for k, v in GOOD.items() if k != field}
        with pytest.raises(T.TokenError):
            T.verify(forge(HEAD, p), [S], now=NOW)


def test_issuer_and_audience():
    with pytest.raises(T.TokenError, match="issuer"):
        T.verify(forge(HEAD, {**GOOD, "iss": "other"}), [S], now=NOW)
    with pytest.raises(T.TokenError, match="issuer"):
        T.verify(forge(HEAD, {k: v for k, v in GOOD.items() if k != "iss"}), [S], now=NOW)
    with pytest.raises(T.TokenError, match="audience"):
        T.verify(forge(HEAD, {**GOOD, "aud": "other"}), [S], now=NOW)
    assert T.verify(forge(HEAD, {**GOOD, "aud": ["x", "carbonx-api"]}), [S], now=NOW)
    with pytest.raises(T.TokenError, match="audience"):
        T.verify(forge(HEAD, {**GOOD, "aud": ["x"]}), [S], now=NOW)
    assert T.verify(forge(HEAD, {**GOOD, "iss": "z", "aud": "y"}), [S], issuer="z", audience="y", now=NOW)


def test_previous_keys_are_accepted_and_unknown_ones_not():
    old, new = b"o" * 32, b"n" * 32
    tok = T.issue(old, {}, now=NOW)
    assert T.verify(tok, [new, old], now=NOW)
    with pytest.raises(T.TokenError):
        T.verify(tok, [new], now=NOW)
    assert T.verify(T.issue(S, {}, now=NOW), S, now=NOW)               # a bare key is accepted too


@pytest.mark.parametrize("bad", ["", "a", "a.b", "a.b.c.d", "..", "a..c", ".b.c", None, 5, b"x.y.z", "é.é.é", "a b.c.d", "a+b.c.d", "a/b.c.d", "a=.b.c"])
def test_malformed_tokens(bad):
    with pytest.raises(T.TokenError):
        T.verify(bad, [S], now=NOW)


def test_oversized_token_rejected_before_any_work():
    with pytest.raises(T.TokenError):
        T.verify("a." * 3000 + "b", [S], now=NOW)


def test_header_and_payload_must_be_json_objects():
    with pytest.raises(T.TokenError):
        T.verify(forge([1, 2], GOOD), [S], now=NOW)
    with pytest.raises(T.TokenError):
        T.verify(forge(HEAD, [1, 2]), [S], now=NOW)
    with pytest.raises(T.TokenError):
        T.verify(forge(b"not json", GOOD), [S], now=NOW)
    with pytest.raises(T.TokenError):
        T.verify(forge(HEAD, b"\xff\xfe"), [S], now=NOW)


def test_signature_checked_before_claims_are_parsed():
    # an unsigned token whose payload is garbage must fail on the signature, not leak a parse error
    h = b64(HEAD)
    with pytest.raises(T.TokenError, match="signature"):
        T.verify(f"{h}.{b64(b'garbage')}.AAAA", [S], now=NOW)


def test_derived_secrets_are_separated_by_purpose():
    assert T.derive_secret("a") != T.derive_secret("b") and T.derive_secret("a", "x") != T.derive_secret("a", "y")
    assert T.derive_secret("a") == T.derive_secret(b"a") and len(T.derive_secret("a")) == 32 and T.derive_secret("a") != b"a"


def test_nan_and_infinity_cannot_be_issued():
    with pytest.raises(ValueError):
        T.issue(S, {"x": float("nan")}, now=NOW)
