"""Strictness tests added after mutation testing of audit (return values must be real booleans / None, not merely falsy)."""
import base64
import json

from app.platform import audit as A

SECRET = "test-secret-for-audit"


def test_verify_inclusion_unknown_side_is_exactly_false():
    leaves = [A.leaf_hash(f"r{i}".encode()) for i in range(3)]
    root = A.merkle_root(leaves).hex()
    path = A.inclusion_path(leaves, 0)
    assert A.verify_inclusion(b"r0", path, root) is True
    assert A.verify_inclusion(b"r0", [("X", path[0][1])] + path[1:], root) is False
    assert A.verify_inclusion(b"r0", path, "0" * 64) is False


def test_signature_checks_return_real_booleans(monkeypatch):
    m = {"a": 1}
    sig = A.sign_manifest(SECRET, m)
    assert A.verify_signature(m, sig, secret=SECRET) is True
    assert A.verify_signature({"a": 2}, sig, secret=SECRET) is False
    assert A.verify_signature(m, {"alg": "none", "sig": sig["sig"]}, secret=SECRET) is False
    assert A.verify_signature(m, {"alg": "Ed25519", "sig": "!!!"}, secret=SECRET) is False
    assert A.verify_signature(m, None, secret=SECRET) is False
    assert A.verify_signature(m, sig, secret=None) is False if sig["alg"] != "Ed25519" else True
    monkeypatch.setattr(A, "HAVE_ED25519", False)
    h = A.sign_manifest(SECRET, m)
    assert h["alg"] == "HMAC-SHA256" and h["kid"] is None
    assert A.verify_signature(m, h, secret=SECRET) is True
    assert A.verify_signature({"a": 3}, h, secret=SECRET) is False
    assert A.verify_signature(m, h, secret=None) is False                      # HMAC cannot be checked without the server secret
    assert A.verify_signature(m, sig, secret=SECRET) is False if sig["alg"] == "Ed25519" else True   # Ed25519 needs the library


def test_extract_returns_none_for_missing_or_garbage_manifest():
    assert A.extract(b"%PDF-1.4 nothing here") is None
    assert A.extract(None) is None
    assert A.extract(b"CARBONX-MANIFEST:@@@") is None
    assert A.extract(b"CARBONX-MANIFEST:" + base64.urlsafe_b64encode(b"not json").rstrip(b"=")) is None
    good = base64.urlsafe_b64encode(json.dumps({"manifest": {}, "signature": {}}).encode()).rstrip(b"=")
    assert A.extract(b"x CARBONX-MANIFEST:" + good + b" y") == {"manifest": {}, "signature": {}}


def test_verify_of_junk_documents_is_invalid_and_never_raises():
    for junk in (None, [], "text", 5, {}, {"manifest": 1, "signature": 2}, {"manifest": {}, "signature": {}}):
        out = A.verify(junk, SECRET)
        assert out["verdict"] == "invalid"
        assert out["checks"]["signature_valid"] is False


def test_pdf_without_reportlab_is_a_clear_503_not_a_crash(db_path, monkeypatch):
    from app import create_app
    from app.platform import audit

    def boom(*a, **k):
        raise ImportError("No module named 'reportlab'")
    monkeypatch.setattr(audit, "render_pdf", boom)
    app = create_app({"DATABASE": db_path, "TESTING": True, "SECRET_KEY": "k" * 40, "RATE_LIMIT_ENABLED": False})
    c = app.test_client()
    from app.db import connect
    conn = connect(db_path)
    from app.platform import apikeys
    admin = conn.execute("SELECT * FROM App_User WHERE role = 'admin' LIMIT 1").fetchone()
    key = apikeys.create(conn, admin, "t", ["read", "admin"])["key"]
    conn.close()
    r = c.get("/api/v1/audit/report?est_id=1&start=2026-11-23&end=2026-11-24", headers={"X-API-Key": key})
    assert r.status_code == 503 and "reportlab" in r.get_json()["error"]
