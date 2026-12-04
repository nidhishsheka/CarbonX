"""Verifiable audit reports: Merkle tree, signatures, tamper detection, PDF, endpoints."""
import base64
import hashlib
import io
import json
import sqlite3

import pytest

from app import create_app
from app.db import connect
from app.platform import audit as A
from app.services import trading

SECRET = "test-secret-for-audit"


# ------------------------------------------------------------------------------------------------ Merkle (RFC 6962)
def L(i):
    return A.leaf_hash(f"record-{i}".encode())


def test_known_rfc6962_vectors():
    assert A.merkle_root([]).hex() == hashlib.sha256(b"").hexdigest() == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert A.leaf_hash(b"").hex() == "6e340b9cffb37a989ca544e6bb780a2c78901d3fb33738768511a30617afa01d"
    assert A.merkle_root([A.leaf_hash(b"")]) == A.leaf_hash(b"")


def test_root_matches_the_recursive_definition_by_hand():
    a, b, c = L(1), L(2), L(3)
    assert A.merkle_root([a, b]) == A.node_hash(a, b)
    assert A.merkle_root([a, b, c]) == A.node_hash(A.node_hash(a, b), c)
    d = L(4)
    assert A.merkle_root([a, b, c, d]) == A.node_hash(A.node_hash(a, b), A.node_hash(c, d))
    e = L(5)
    assert A.merkle_root([a, b, c, d, e]) == A.node_hash(A.node_hash(A.node_hash(a, b), A.node_hash(c, d)), e)


@pytest.mark.parametrize("n", list(range(1, 19)) + [31, 32, 33])
def test_every_inclusion_proof_verifies_and_only_for_its_own_record(n):
    leaves = [L(i) for i in range(n)]
    root = A.merkle_root(leaves).hex()
    for i in range(n):
        path = A.inclusion_path(leaves, i)
        assert A.verify_inclusion(f"record-{i}".encode(), path, root)
        assert not A.verify_inclusion(f"record-{i + 1}".encode(), path, root)
        assert not A.verify_inclusion(f"record-{i}".encode(), path, "0" * 64)
        if path:
            flipped = [(("L" if s == "R" else "R"), h) for s, h in path[:1]] + path[1:]
            assert not A.verify_inclusion(f"record-{i}".encode(), flipped, root)
            bad = [(path[0][0], "00" * 32)] + path[1:]
            assert not A.verify_inclusion(f"record-{i}".encode(), bad, root)


def test_proof_length_is_logarithmic_and_index_is_checked():
    leaves = [L(i) for i in range(100)]
    assert max(len(A.inclusion_path(leaves, i)) for i in range(100)) <= 7
    for bad in (-1, 100):
        with pytest.raises(A.AuditError):
            A.inclusion_path(leaves, bad)
    assert A.inclusion_path([L(0)], 0) == []


def test_order_and_content_change_the_root():
    leaves = [L(i) for i in range(6)]
    root = A.merkle_root(leaves)
    assert A.merkle_root(leaves[1:] + leaves[:1]) != root and A.merkle_root(leaves[:-1]) != root and A.merkle_root(leaves + [L(9)]) != root
    assert A.merkle_root(leaves[:2] + [L(99)] + leaves[3:]) != root


def test_leaf_and_node_hashes_are_domain_separated():
    a, b = L(1), L(2)
    assert A.leaf_hash(a + b) != A.node_hash(a, b)                       # a leaf can never be passed off as an inner node


def test_proof_with_unknown_side_or_bad_hex_is_rejected():
    leaves = [L(i) for i in range(4)]
    root = A.merkle_root(leaves).hex()
    path = A.inclusion_path(leaves, 1)
    assert not A.verify_inclusion(b"record-1", [("X", path[0][1])] + path[1:], root)
    with pytest.raises(ValueError):
        A.verify_inclusion(b"record-1", [("L", "zz")], root)


# ------------------------------------------------------------------------------------------------ signatures
MANIFEST = {"v": 1, "kind": "carbonx.audit", "est_id": 3, "merkle_root": "ab" * 32, "record_count": 5}


def test_ed25519_signature_can_be_checked_with_only_the_public_key():
    sig = A.sign_manifest(SECRET, MANIFEST)
    pub = A.public_key_info(SECRET)
    assert sig["alg"] == "Ed25519" and sig["kid"] == pub["kid"] and len(pub["kid"]) == 16
    assert A.verify_signature(MANIFEST, sig, public_key_b64=pub["public_key"])             # no secret involved
    assert A.verify_signature(MANIFEST, sig, secret=SECRET)


def test_signature_breaks_on_any_manifest_change():
    sig = A.sign_manifest(SECRET, MANIFEST)
    pub = A.public_key_info(SECRET)["public_key"]
    for edit in ({"est_id": 4}, {"merkle_root": "cd" * 32}, {"record_count": 6}, {"extra": 1}, {"v": 2}):
        assert not A.verify_signature({**MANIFEST, **edit}, sig, public_key_b64=pub)
    assert not A.verify_signature({k: v for k, v in MANIFEST.items() if k != "est_id"}, sig, public_key_b64=pub)


def test_wrong_key_and_malformed_signatures():
    sig = A.sign_manifest(SECRET, MANIFEST)
    assert not A.verify_signature(MANIFEST, sig, secret="other-secret")
    assert not A.verify_signature(MANIFEST, sig, public_key_b64=A.public_key_info("other-secret")["public_key"])
    for bad in (None, {}, {"alg": "Ed25519"}, {"alg": "Ed25519", "sig": "!!notbase64"}, {"alg": "Ed25519", "sig": ""}, {"alg": "none", "sig": sig["sig"]},
                {"alg": "HMAC-SHA256", "sig": sig["sig"]}, {"alg": "Ed25519", "sig": base64.b64encode(b"x" * 64).decode()}, "str", 5):
        assert not A.verify_signature(MANIFEST, bad, secret=SECRET)
    assert not A.verify_signature(MANIFEST, sig, public_key_b64="not base64!")
    assert not A.verify_signature(MANIFEST, sig, public_key_b64=base64.b64encode(b"short").decode())


def test_signing_key_is_stable_per_secret_and_distinct_across_secrets():
    assert A.public_key_info("a") == A.public_key_info("a") and A.public_key_info("a")["kid"] != A.public_key_info("b")["kid"]
    assert A.sign_manifest("a", MANIFEST) == A.sign_manifest("a", MANIFEST)             # Ed25519 is deterministic


def test_hmac_fallback_when_cryptography_is_missing(monkeypatch):
    monkeypatch.setattr(A, "HAVE_ED25519", False)
    sig = A.sign_manifest(SECRET, MANIFEST)
    assert sig["alg"] == "HMAC-SHA256" and sig["kid"] is None and A.public_key_info(SECRET)["public_key"] is None
    assert A.verify_signature(MANIFEST, sig, secret=SECRET)
    assert not A.verify_signature(MANIFEST, sig, secret="x") and not A.verify_signature({**MANIFEST, "est_id": 9}, sig, secret=SECRET)
    assert not A.verify_signature(MANIFEST, sig)                                         # HMAC cannot be checked without the secret
    monkeypatch.undo()
    assert A.verify_signature(MANIFEST, sig, secret=SECRET)                                       # an HMAC signature still verifies by HMAC
    assert not A.verify_signature(MANIFEST, dict(sig, alg="Ed25519"), secret=SECRET)              # but cannot be relabelled as Ed25519


def test_canonical_form_is_order_independent_and_rejects_nan():
    assert A.canonical({"b": 1, "a": 2}) == A.canonical({"a": 2, "b": 1}) == b'{"a":2,"b":1}'
    with pytest.raises(ValueError):
        A.canonical({"x": float("nan")})


# ------------------------------------------------------------------------------------------------ dates
@pytest.mark.parametrize("s,e", [("2026-01-01", "2026-01-01"), ("2026-01-01", "2027-01-02"), ("2024-02-29", "2024-03-01")])
def test_good_periods(s, e):
    assert A.check_period(s, e) == (s, e)


@pytest.mark.parametrize("s,e", [("2026-01-02", "2026-01-01"), ("2026-01-01", "2027-01-03"), ("2026-13-01", "2026-12-01"), ("2026-02-30", "2026-03-01"), ("20260101", "20260102"),
                                 ("2026-1-1", "2026-1-2"), ("", "2026-01-01"), (None, None), ("2026-01-01", "tomorrow"), ("2026-01-01 00:00", "2026-01-02"), ("2026-01-01T00:00:00", "2026-01-02")])
def test_bad_periods(s, e):
    with pytest.raises(A.AuditError):
        A.check_period(s, e)


# ------------------------------------------------------------------------------------------------ database-backed
@pytest.fixture
def conn(db_path):
    create_app({"DATABASE": db_path, "TESTING": True})
    c = connect(db_path)
    yield c
    c.close()


def make_trades(conn, a, b, n=4, start="2026-03-01"):
    ids = []
    for i in range(n):
        seller, buyer = (a, b) if i % 2 == 0 else (b, a)
        ids.append(trading.direct_trade(conn, seller, buyer, 1.0 + i, 10.0 + i)["transaction_id"])
    for i, tid in enumerate(ids):
        conn.execute("UPDATE Credit_Transaction SET created_at = ? WHERE transaction_id = ?", (f"{start[:8]}{10 + i:02d} 12:00:00", tid))
    conn.commit()
    return ids


@pytest.fixture
def trades(conn, two_sellers):
    a, b = two_sellers
    return {"a": a, "b": b, "ids": make_trades(conn, a, b)}


def test_collect_scopes_by_establishment_and_period(conn, trades):
    a, b = trades["a"], trades["b"]
    allr = A.collect(conn, a, "2026-03-01", "2026-03-31")
    assert [r["transaction_id"] for r in allr] == trades["ids"] and [r["block_id"] for r in allr] == sorted(r["block_id"] for r in allr)
    assert [r["side"] for r in allr] == ["sell", "buy", "sell", "buy"]
    only_mid = A.collect(conn, a, "2026-03-11", "2026-03-12")
    assert [r["transaction_id"] for r in only_mid] == trades["ids"][1:3]                    # both boundary dates are inclusive
    assert A.collect(conn, a, "2026-04-01", "2026-04-30") == []
    third = [r[0] for r in conn.execute("SELECT est_id FROM Establishment WHERE est_id NOT IN (?, ?) LIMIT 1", (a, b))][0]
    assert A.collect(conn, third, "2026-03-01", "2026-03-31") == []


def test_record_format_ties_into_the_ledger(conn, trades):
    r = A.collect(conn, trades["a"], "2026-03-01", "2026-03-31")[0]
    block = conn.execute("SELECT * FROM Trade_Block WHERE block_id = ?", (r["block_id"],)).fetchone()
    assert r["record"] == f"{block['block_id']}|{block['hash']}|{block['payload']}".encode() and r["leaf"] == A.leaf_hash(r["record"]).hex()
    assert json.loads(block["payload"])["transaction_id"] == r["transaction_id"]


def test_collect_max_block_and_record_cap(conn, trades, monkeypatch):
    blocks = [r["block_id"] for r in A.collect(conn, trades["a"], "2026-03-01", "2026-03-31")]
    assert [r["block_id"] for r in A.collect(conn, trades["a"], "2026-03-01", "2026-03-31", max_block=blocks[1])] == blocks[:2]
    monkeypatch.setattr(A, "MAX_RECORDS", 3)
    with pytest.raises(A.AuditError, match="too many"):
        A.collect(conn, trades["a"], "2026-03-01", "2026-03-31")
    monkeypatch.setattr(A, "MAX_RECORDS", 4)
    assert len(A.collect(conn, trades["a"], "2026-03-01", "2026-03-31")) == 4


def issue(conn, a, secret=SECRET, start="2026-03-01", end="2026-03-31"):
    return A.issue(conn, a, start, end, secret, user_id=1, now=1_800_000_000)


def test_issue_builds_a_signed_consistent_manifest(conn, trades):
    got = issue(conn, trades["a"])
    m = got["manifest"]
    assert m["record_count"] == 4 == len(got["records"]) and m["est_id"] == trades["a"] and m["kind"] == "carbonx.audit" and m["generated_at"] == "2027-01-15T08:00:00Z"
    assert m["merkle_root"] == A.merkle_root([bytes.fromhex(r["leaf"]) for r in got["records"]]).hex()
    head = conn.execute("SELECT block_id, hash FROM Trade_Block ORDER BY block_id DESC LIMIT 1").fetchone()
    assert (m["ledger_head_block"], m["ledger_head_hash"], m["ledger_ok"]) == (head[0], head[1], True)
    t = m["totals"]
    assert t["trades"] == 4 and t["credits_sold"] == 4.0 and t["credits_bought"] == 6.0 and t["value_sold"] == 1.0 * 10 + 3.0 * 12 and t["value_bought"] == 2.0 * 11 + 4.0 * 13
    assert A.verify_signature(m, got["signature"], secret=SECRET) and got["public_key"]["alg"] == "Ed25519"
    row = conn.execute("SELECT * FROM Audit_Report").fetchone()
    assert row["est_id"] == trades["a"] and row["merkle_root"] == m["merkle_root"] and json.loads(row["manifest"])["manifest"] == m


def test_issue_validates_input(conn, trades):
    with pytest.raises(A.AuditError):
        issue(conn, 99999)
    with pytest.raises(A.AuditError):
        A.issue(conn, trades["a"], "2026-03-31", "2026-03-01", SECRET)
    assert conn.execute("SELECT COUNT(*) FROM Audit_Report").fetchone()[0] == 0


def test_verify_full_pass(conn, trades):
    got = issue(conn, trades["a"])
    doc = {"manifest": got["manifest"], "signature": got["signature"]}
    r = A.verify(doc, SECRET, conn=conn, records=[x["record"].decode() for x in got["records"]])
    assert r["verdict"] == "valid" and r["problems"] == [] and all(v is True for v in r["checks"].values())


def test_signature_only_verification_says_what_it_did_not_check(conn, trades):
    got = issue(conn, trades["a"])
    r = A.verify({"manifest": got["manifest"], "signature": got["signature"]}, SECRET)
    assert r["verdict"] == "valid" and r["checks"]["signature_valid"] is True and r["checks"]["database_match"] is None and "Signature checked only" in r["note"]


def test_later_trades_do_not_invalidate_an_earlier_report(conn, trades):
    got = issue(conn, trades["a"])
    make_trades(conn, trades["a"], trades["b"], n=2)                         # new trades after the report's ledger head, same period
    r = A.verify({"manifest": got["manifest"], "signature": got["signature"]}, SECRET, conn=conn)
    assert r["verdict"] == "valid" and r["checks"]["database_match"] is True


def drop_locks(conn):
    for t in ("trade_block_no_update", "trade_block_no_delete", "credit_tx_locked_update", "credit_tx_locked_delete"):
        conn.execute(f"DROP TRIGGER IF EXISTS {t}")


def test_tampering_with_a_reported_block_is_detected(conn, trades):
    got = issue(conn, trades["a"])
    drop_locks(conn)
    target = got["records"][1]
    payload = json.loads(target["payload"])
    payload["credit_amount"] = 999.0
    conn.execute("UPDATE Trade_Block SET payload = ? WHERE block_id = ?", (json.dumps(payload, sort_keys=True, separators=(",", ":")), target["block_id"]))
    conn.commit()
    r = A.verify({"manifest": got["manifest"], "signature": got["signature"]}, SECRET, conn=conn)
    assert r["verdict"] == "invalid" and r["checks"]["database_match"] is False and r["checks"]["ledger_ok_now"] is False and r["checks"]["signature_valid"] is True


def test_tampering_with_the_underlying_trade_is_caught_by_the_chain_check(conn, trades):
    got = issue(conn, trades["a"])
    drop_locks(conn)
    conn.execute("UPDATE Credit_Transaction SET credit_amount = credit_amount + 1 WHERE transaction_id = ?", (trades["ids"][0],))
    conn.commit()
    r = A.verify({"manifest": got["manifest"], "signature": got["signature"]}, SECRET, conn=conn)
    assert r["verdict"] == "invalid" and r["checks"]["ledger_ok_now"] is False and "does not verify now" in " ".join(r["problems"])


def test_a_rewritten_head_block_is_detected(conn, trades):
    got = issue(conn, trades["a"])
    drop_locks(conn)
    head = got["manifest"]["ledger_head_block"]
    conn.execute("UPDATE Trade_Block SET hash = ? WHERE block_id = ?", ("f" * 64, head))
    conn.commit()
    r = A.verify({"manifest": got["manifest"], "signature": got["signature"]}, SECRET, conn=conn)
    assert r["verdict"] == "invalid" and r["checks"]["head_unchanged"] is False


def test_a_deleted_block_is_detected(conn, trades):
    got = issue(conn, trades["a"])
    drop_locks(conn)
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("DELETE FROM Trade_Block WHERE block_id = ?", (got["records"][2]["block_id"],))
    conn.commit()
    r = A.verify({"manifest": got["manifest"], "signature": got["signature"]}, SECRET, conn=conn)
    assert r["verdict"] == "invalid" and r["checks"]["database_match"] is False


@pytest.mark.parametrize("edit", [{"est_id": 99}, {"record_count": 3}, {"merkle_root": "00" * 32}, {"period_end": "2026-04-30"}, {"ledger_head_hash": "0" * 64}, {"ledger_ok": False},
                                  {"totals": {"trades": 0}}, {"est_name": "Someone Else"}])
def test_any_manifest_edit_is_an_invalid_signature(conn, trades, edit):
    got = issue(conn, trades["a"])
    r = A.verify({"manifest": {**got["manifest"], **edit}, "signature": got["signature"]}, SECRET, conn=conn)
    assert r["verdict"] == "invalid" and r["checks"]["signature_valid"] is False and r["checks"]["database_match"] is None


def test_supplied_records_must_match_the_root_exactly(conn, trades):
    got = issue(conn, trades["a"])
    doc = {"manifest": got["manifest"], "signature": got["signature"]}
    recs = [x["record"].decode() for x in got["records"]]
    assert A.verify(doc, SECRET, records=recs)["verdict"] == "valid"
    for bad in (recs[1:], recs[::-1], recs + ["extra"], [recs[0] + " "] + recs[1:], [], ["x"]):
        r = A.verify(doc, SECRET, records=bad)
        assert r["verdict"] == "invalid" and r["checks"]["records_match_root"] is False
    assert A.verify(doc, SECRET, records=[1, 2])["checks"]["records_match_root"] is False


@pytest.mark.parametrize("doc", [None, {}, {"manifest": None}, {"manifest": {}, "signature": {}}, {"manifest": {"kind": "other"}, "signature": {}}, {"manifest": [], "signature": []}, "x"])
def test_non_manifests_are_invalid_not_errors(doc):
    r = A.verify(doc, SECRET)
    assert r["verdict"] == "invalid" and r["problems"]


def test_empty_period_is_a_valid_empty_report(conn, trades):
    got = issue(conn, trades["a"], start="2026-04-01", end="2026-04-30")
    assert got["manifest"]["record_count"] == 0 and got["manifest"]["merkle_root"] == hashlib.sha256(b"").hexdigest()
    assert A.verify({"manifest": got["manifest"], "signature": got["signature"]}, SECRET, conn=conn, records=[])["verdict"] == "valid"


def test_proof_for_a_trade(conn, trades):
    got = issue(conn, trades["a"])
    blk = got["records"][2]["block_id"]
    p = A.proof_for(conn, trades["a"], "2026-03-01", "2026-03-31", blk)
    assert p["root"] == got["manifest"]["merkle_root"] and p["index"] == 2 and p["size"] == 4
    assert A.verify_inclusion(p["record"].encode(), [tuple(x) for x in p["path"]], got["manifest"]["merkle_root"])
    assert not A.verify_inclusion(p["record"].encode() + b"x", [tuple(x) for x in p["path"]], got["manifest"]["merkle_root"])
    with pytest.raises(A.AuditError):
        A.proof_for(conn, trades["a"], "2026-03-01", "2026-03-31", 99999)


# ------------------------------------------------------------------------------------------------ PDF
def test_pdf_embeds_the_manifest_and_survives_a_roundtrip(conn, trades):
    got = issue(conn, trades["a"])
    pdf = A.render_pdf(got["manifest"], got["signature"], got["records"], got["public_key"])
    assert pdf.startswith(b"%PDF") and pdf.rstrip().endswith(b"%%EOF")
    doc = A.extract(pdf)
    assert doc == {"manifest": got["manifest"], "signature": got["signature"]}
    assert A.verify(doc, SECRET, conn=conn)["verdict"] == "valid"


def test_pdf_text_contains_the_facts_a_reader_checks(conn, trades):
    from pypdf import PdfReader
    got = issue(conn, trades["a"])
    pdf = A.render_pdf(got["manifest"], got["signature"], got["records"], got["public_key"])
    text = "\n".join(p.extract_text() for p in PdfReader(io.BytesIO(pdf)).pages)
    m = got["manifest"]
    for needle in (m["est_name"], m["period_start"], m["merkle_root"][:30], m["ledger_head_hash"][:30], "Ed25519", got["public_key"]["kid"], "How to verify", got["records"][0]["leaf"][:16]):
        assert needle in text.replace("\n", ""), needle


def test_pdf_paginates_and_prints_a_notice_for_empty_reports(conn, trades):
    from pypdf import PdfReader
    got = issue(conn, trades["a"])
    many = [dict(got["records"][0], block_id=i, leaf=hashlib.sha256(str(i).encode()).hexdigest()) for i in range(120)]
    pdf = A.render_pdf({**got["manifest"], "record_count": 120}, got["signature"], many, got["public_key"])
    assert len(PdfReader(io.BytesIO(pdf)).pages) >= 3
    empty = issue(conn, trades["a"], start="2026-04-01", end="2026-04-30")
    pdf = A.render_pdf(empty["manifest"], empty["signature"], [], empty["public_key"])
    assert "No ledgered trades in this period" in PdfReader(io.BytesIO(pdf)).pages[0].extract_text()


def test_pdf_with_hostile_names_still_renders(conn, trades):
    conn.execute("UPDATE Establishment SET est_name = ? WHERE est_id = ?", ("<b>Evil</b> & <i>Co</i> <para>", trades["b"]))
    conn.execute("UPDATE Establishment SET est_name = ? WHERE est_id = ?", ("A&B <Ltd>", trades["a"]))
    conn.commit()
    got = issue(conn, trades["a"])
    pdf = A.render_pdf(got["manifest"], got["signature"], got["records"], got["public_key"])
    from pypdf import PdfReader
    text = PdfReader(io.BytesIO(pdf)).pages[0].extract_text()
    assert "A&B <Ltd>" in text and "<b>Evil</b>" in text


def test_extract_rejects_garbage_and_damaged_manifests(conn, trades):
    got = issue(conn, trades["a"])
    assert A.extract(b"") is None and A.extract(None) is None and A.extract(b"%PDF-1.4 nothing here") is None
    assert A.extract(b"CARBONX-MANIFEST:!!!") is None and A.extract(b"CARBONX-MANIFEST:AAAA") is None
    tag = A.embed(got["manifest"], got["signature"])
    assert A.extract(tag.encode())["manifest"] == got["manifest"]
    assert A.extract(tag[:-5].encode()) is None


def test_editing_the_manifest_inside_a_pdf_is_caught(conn, trades):
    got = issue(conn, trades["a"])
    forged = dict(got["manifest"], record_count=0)
    pdf = A.render_pdf(forged, got["signature"], [], got["public_key"])               # attacker re-embeds an edited manifest with the old signature
    r = A.verify(A.extract(pdf), SECRET, conn=conn)
    assert r["verdict"] == "invalid" and r["checks"]["signature_valid"] is False
