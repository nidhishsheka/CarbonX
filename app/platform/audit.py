"""Verifiable audit reports.

What "verifiable" means here, precisely:
  1. Records.  Every trade an establishment took part in during a period is read together with its ledger block. A record
     is `"<block_id>|<block_hash>|<block_payload>"`; the block hash already commits to the previous block, so each record
     is tied into the hash chain.
  2. Merkle tree.  Records are the leaves of an RFC 6962 style Merkle tree (leaf = SHA-256(0x00 || record), node =
     SHA-256(0x01 || left || right)). The root commits to the whole set and its order; one record can be proven to belong
     to it with a short path, without the other records.
  3. Manifest.  The establishment, period, record count, Merkle root, ledger head (block id + hash) and whether the whole
     chain verified at that moment, signed with Ed25519 (key derived from SECRET_KEY; the public key is published, so a
     third party can check a manifest without any access to this system). If the `cryptography` package is missing the
     signature falls back to HMAC-SHA256, which only this server can check, and says so in the manifest.
  4. Verification.  Anyone can check the signature and, if given the records, recompute the root. A signed-in user entitled
     to the establishment can additionally compare against the live database: every record up to the manifest's ledger
     head is re-read and re-hashed, and the head block is looked up.

What it does NOT prove: that the trades are economically true (only that this ledger recorded them and has not been
altered since), and the printed table in a PDF is covered only through the records' leaf hashes - a verifier must hash the
rows, they are not signed as pixels. The signing key lives in the application secret; anchoring the root on a public
chain (Phase 10) is what removes the need to trust this server's clock and key.
"""
import base64
import hashlib
import hmac
import io
import json
import re
import time
import uuid
from datetime import date, datetime, timedelta, timezone

from ..services import ledger

try:                                                       # optional: Ed25519 gives third-party verifiability
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
    HAVE_ED25519 = True
except Exception:                                          # noqa: BLE001
    HAVE_ED25519 = False

MAX_SPAN_DAYS = 366
MAX_RECORDS = 20000
MANIFEST_TAG = "CARBONX-MANIFEST:"


class AuditError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------- Merkle tree (RFC 6962)
def leaf_hash(record):
    return hashlib.sha256(b"\x00" + record).digest()


def node_hash(left, right):
    return hashlib.sha256(b"\x01" + left + right).digest()


def _split(n):
    k = 1
    while k * 2 < n:
        k *= 2
    return k


def merkle_root(leaves):
    """leaves: list of leaf hashes (bytes)."""
    n = len(leaves)
    if n == 0:
        return hashlib.sha256(b"").digest()
    if n == 1:
        return leaves[0]
    k = _split(n)
    return node_hash(merkle_root(leaves[:k]), merkle_root(leaves[k:]))


def inclusion_path(leaves, index):
    """Sibling hashes from the leaf up to the root: a list of ("L"|"R", hex) where the side is the SIBLING's side."""
    n = len(leaves)
    if not 0 <= index < n:
        raise AuditError("index out of range")
    if n == 1:
        return []
    k = _split(n)
    if index < k:
        return inclusion_path(leaves[:k], index) + [("R", merkle_root(leaves[k:]).hex())]
    return inclusion_path(leaves[k:], index - k) + [("L", merkle_root(leaves[:k]).hex())]


def verify_inclusion(record, path, root_hex):
    h = leaf_hash(record)
    for side, sib in path:
        s = bytes.fromhex(sib)
        h = node_hash(h, s) if side == "R" else node_hash(s, h) if side == "L" else None
        if h is None:
            return False
    return hmac.compare_digest(h.hex(), root_hex)


# ---------------------------------------------------------------------------------------------- signing
def _seed(secret):
    return hmac.new(secret.encode("utf-8") if isinstance(secret, str) else secret, b"carbonx-audit-ed25519-v1", hashlib.sha256).digest()


def _private(secret):
    return Ed25519PrivateKey.from_private_bytes(_seed(secret))


def public_key_info(secret):
    if not HAVE_ED25519:
        return {"alg": "HMAC-SHA256", "kid": None, "public_key": None, "note": "install 'cryptography' for third-party-verifiable Ed25519 signatures"}
    raw = _private(secret).public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return {"alg": "Ed25519", "kid": hashlib.sha256(raw).hexdigest()[:16], "public_key": base64.b64encode(raw).decode("ascii")}


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def sign_manifest(secret, manifest):
    msg = canonical(manifest)
    if HAVE_ED25519:
        info = public_key_info(secret)
        return {"alg": "Ed25519", "kid": info["kid"], "sig": base64.b64encode(_private(secret).sign(msg)).decode("ascii")}
    mac = hmac.new(_seed(secret), msg, hashlib.sha256).digest()
    return {"alg": "HMAC-SHA256", "kid": None, "sig": base64.b64encode(mac).decode("ascii")}


def verify_signature(manifest, signature, secret=None, public_key_b64=None):
    """Ed25519 can be checked with a public key alone (`public_key_b64`); HMAC needs the server secret."""
    try:
        msg, raw = canonical(manifest), base64.b64decode(signature["sig"], validate=True)
        alg = signature.get("alg")
    except Exception:                                      # noqa: BLE001
        return False
    if alg == "Ed25519":
        if not HAVE_ED25519:
            return False
        try:
            pub = Ed25519PublicKey.from_public_bytes(base64.b64decode(public_key_b64, validate=True)) if public_key_b64 else _private(secret).public_key()
            pub.verify(raw, msg)
            return True
        except (InvalidSignature, ValueError, TypeError):
            return False
    if alg == "HMAC-SHA256" and secret is not None:
        return hmac.compare_digest(hmac.new(_seed(secret), msg, hashlib.sha256).digest(), raw)
    return False


# ---------------------------------------------------------------------------------------------- records
def parse_date(text, label):
    try:
        d = date.fromisoformat(str(text))
    except ValueError:
        raise AuditError(f"{label} must be a date like 2026-01-31")
    if str(text) != d.isoformat():
        raise AuditError(f"{label} must be a date like 2026-01-31")
    return d


def check_period(start, end):
    s, e = parse_date(start, "start"), parse_date(end, "end")
    if e < s:
        raise AuditError("end must not be before start")
    if (e - s).days > MAX_SPAN_DAYS:
        raise AuditError(f"a report can cover at most {MAX_SPAN_DAYS} days")
    return s.isoformat(), e.isoformat()


def record_bytes(block_id, block_hash, payload):
    return f"{block_id}|{block_hash}|{payload}".encode("utf-8")


def collect(conn, est_id, start, end, max_block=None):
    """Ledgered trades of one establishment in [start, end] (dates), oldest block first. Returns a list of dicts."""
    sql = ("SELECT b.block_id, b.hash, b.payload, t.transaction_id, t.seller_est_id, t.buyer_est_id, t.credit_amount, t.price_per_credit, "
           "t.total_amount, t.created_at, s.est_name AS seller_name, y.est_name AS buyer_name "
           "FROM Trade_Block b JOIN Credit_Transaction t ON t.transaction_id = b.transaction_id "
           "JOIN Establishment s ON s.est_id = t.seller_est_id JOIN Establishment y ON y.est_id = t.buyer_est_id "
           "WHERE (t.seller_est_id = ? OR t.buyer_est_id = ?) AND date(t.created_at) BETWEEN ? AND ?")
    args = [est_id, est_id, start, end]
    if max_block is not None:
        sql, args = sql + " AND b.block_id <= ?", args + [max_block]
    rows = conn.execute(sql + " ORDER BY b.block_id LIMIT ?", args + [MAX_RECORDS + 1]).fetchall()
    if len(rows) > MAX_RECORDS:
        raise AuditError(f"too many trades for one report (more than {MAX_RECORDS}); use a shorter period")
    out = []
    for r in rows:
        d = dict(r)
        d["record"] = record_bytes(d["block_id"], d["hash"], d["payload"])
        d["leaf"] = leaf_hash(d["record"]).hex()
        d["side"] = "sell" if d["seller_est_id"] == est_id else "buy"
        out.append(d)
    return out


def _totals(records):
    t = {"trades": len(records), "credits_sold": 0.0, "credits_bought": 0.0, "value_sold": 0.0, "value_bought": 0.0}
    for r in records:
        side = "sold" if r["side"] == "sell" else "bought"
        t[f"credits_{side}"] += r["credit_amount"]
        t[f"value_{side}"] += r["total_amount"]
    return {k: (v if isinstance(v, int) else round(v, 4)) for k, v in t.items()}


def build_manifest(conn, est_id, start, end, records, now=None, report_uid=None):
    start, end = check_period(start, end)
    est = conn.execute("SELECT est_name FROM Establishment WHERE est_id = ?", (est_id,)).fetchone()
    if est is None:
        raise AuditError("establishment not found")
    head = conn.execute("SELECT block_id, hash FROM Trade_Block ORDER BY block_id DESC LIMIT 1").fetchone()
    chain = ledger.verify_chain(conn)
    now = time.time() if now is None else now
    rep = conn.execute("SELECT allowed_limit, actual_emission FROM Carbon_Report_View WHERE est_id = ?", (est_id,)).fetchone()
    from ..services import compliance
    av = compliance.annual_view(conn, est_id)
    year = av["year"] if av["records"] else None                    # the year the emission figures describe; None = all years added together
    if year is not None:
        rep = {"allowed_limit": av["allowed_kg"], "actual_emission": av["actual_kg"]}
    return {
        "v": 1, "kind": "carbonx.audit", "report_uid": report_uid or uuid.uuid4().hex,
        "est_id": est_id, "est_name": est["est_name"], "period_start": start, "period_end": end,
        "generated_at": datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "record_count": len(records), "merkle_root": merkle_root([bytes.fromhex(r["leaf"]) for r in records]).hex(),
        "ledger_head_block": head["block_id"] if head else 0, "ledger_head_hash": head["hash"] if head else ledger.GENESIS,
        "ledger_ok": bool(chain["ok"]), "totals": _totals(records),
        "emissions": None if rep is None else {"year": year, "allowed_limit_kg": round(rep["allowed_limit"] or 0, 2), "actual_emission_kg": round(rep["actual_emission"] or 0, 2)},
    }


def issue(conn, est_id, start, end, secret, user_id=None, now=None):
    """-> {"manifest", "signature", "records", "public_key"}; stores a copy of the manifest in Audit_Report."""
    start, end = check_period(start, end)
    records = collect(conn, est_id, start, end)
    manifest = build_manifest(conn, est_id, start, end, records, now=now)
    sig = sign_manifest(secret, manifest)
    conn.execute("INSERT INTO Audit_Report (est_id, user_id, period_start, period_end, merkle_root, record_count, manifest) VALUES (?,?,?,?,?,?,?)",
                 (est_id, user_id, start, end, manifest["merkle_root"], manifest["record_count"], json.dumps({"manifest": manifest, "signature": sig}, sort_keys=True)))
    conn.commit()
    return {"manifest": manifest, "signature": sig, "records": records, "public_key": public_key_info(secret)}


# ---------------------------------------------------------------------------------------------- verification
def verify(doc, secret, conn=None, records=None, public_key_b64=None):
    """doc = {"manifest": {...}, "signature": {...}}. Returns a report with a plain verdict and every problem found.

    Checks, in order: signature; (if `records` given) Merkle root recomputed from them; (if `conn` given) the live
    database - every ledgered trade of the establishment in the period up to the manifest's ledger head must re-hash to the
    same root, the head block must still have the recorded hash, and the chain must verify now."""
    problems, checks = [], {"signature_valid": False, "records_match_root": None, "database_match": None, "head_unchanged": None, "ledger_ok_now": None}
    doc = doc if isinstance(doc, dict) else {}
    m, sig = doc.get("manifest"), doc.get("signature")
    if not isinstance(m, dict) or not isinstance(sig, dict) or m.get("kind") != "carbonx.audit":
        return {"verdict": "invalid", "checks": checks, "problems": ["not a CarbonX audit manifest"]}
    checks["signature_valid"] = verify_signature(m, sig, secret=secret, public_key_b64=public_key_b64)
    if not checks["signature_valid"]:
        problems.append("signature does not match the manifest (it was altered or was not issued by this key)")
        return {"verdict": "invalid", "checks": checks, "problems": problems}
    if records is not None:
        try:
            recs = [r.encode("utf-8") if isinstance(r, str) else bytes(r) for r in records]
            ok = merkle_root([leaf_hash(r) for r in recs]).hex() == m["merkle_root"] and len(recs) == m["record_count"]
        except Exception:                                  # noqa: BLE001
            ok = False
        checks["records_match_root"] = ok
        if not ok:
            problems.append("the records supplied do not hash to the manifest's Merkle root")
    if conn is not None:
        head = conn.execute("SELECT hash FROM Trade_Block WHERE block_id = ?", (m["ledger_head_block"],)).fetchone()
        checks["head_unchanged"] = (head is not None and head["hash"] == m["ledger_head_hash"]) if m["ledger_head_block"] else True
        if not checks["head_unchanged"]:
            problems.append(f"ledger block {m['ledger_head_block']} no longer has the recorded hash")
        live = collect(conn, m["est_id"], m["period_start"], m["period_end"], max_block=m["ledger_head_block"])
        root = merkle_root([bytes.fromhex(r["leaf"]) for r in live]).hex()
        checks["database_match"] = root == m["merkle_root"] and len(live) == m["record_count"]
        if not checks["database_match"]:
            problems.append(f"the database now holds {len(live)} matching ledger record(s) for this period; the report listed {m['record_count']}, or their contents differ")
        v = ledger.verify_chain(conn)
        checks["ledger_ok_now"] = bool(v["ok"])
        if not v["ok"]:
            problems.append("the trade ledger does not verify now")
    failed = [k for k, v in checks.items() if v is False]
    return {"verdict": "valid" if not failed else "invalid", "checks": checks, "problems": problems,
            "note": ("Signature checked only; supply records or sign in to compare with the database." if records is None and conn is None else None)}


def proof_for(conn, est_id, start, end, block_id):
    start, end = check_period(start, end)
    records = collect(conn, est_id, start, end)
    for i, r in enumerate(records):
        if r["block_id"] == block_id:
            leaves = [bytes.fromhex(x["leaf"]) for x in records]
            return {"block_id": block_id, "record": r["record"].decode("utf-8"), "index": i, "size": len(records),
                    "path": inclusion_path(leaves, i), "root": merkle_root(leaves).hex()}
    raise AuditError("that trade is not in this establishment's report for the period")


# ---------------------------------------------------------------------------------------------- PDF
def embed(manifest, signature):
    return MANIFEST_TAG + base64.urlsafe_b64encode(canonical({"manifest": manifest, "signature": signature})).decode("ascii").rstrip("=")


def extract(pdf_bytes):
    """Read the manifest back out of a report PDF (plain byte search; no PDF library needed). Returns doc or None."""
    m = re.search(rb"CARBONX-MANIFEST:([A-Za-z0-9_-]+)", pdf_bytes or b"")
    if not m:
        return None
    try:
        raw = m.group(1).decode("ascii")
        return json.loads(base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)))
    except Exception:                                      # noqa: BLE001
        return None


def render_pdf(manifest, signature, records, public_key):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buf = io.BytesIO()
    esc = lambda s: str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")   # noqa: E731
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4), leftMargin=14 * mm, rightMargin=14 * mm, topMargin=14 * mm, bottomMargin=16 * mm,
                            title=f"CarbonX audit report - {manifest['est_name']}", author="CarbonX", subject=embed(manifest, signature),
                            keywords="carbonx audit merkle", pageCompression=0)
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], alignment=0, fontSize=20, leading=24, spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12.5, spaceBefore=10, spaceAfter=4)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9, leading=12)
    mono = ParagraphStyle("m", parent=body, fontName="Courier", fontSize=7.6, leading=10)
    ink, grey, rule = colors.HexColor("#14342b"), colors.HexColor("#5b6b66"), colors.HexColor("#cfd8d4")

    def tbl(rows, widths, head=True, font=8.3, align_right=()):
        t = Table(rows, colWidths=widths, repeatRows=1 if head else 0)
        st = [("FONTSIZE", (0, 0), (-1, -1), font), ("TEXTCOLOR", (0, 0), (-1, -1), ink), ("LINEBELOW", (0, 0), (-1, -1), 0.25, rule),
              ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
        if head:
            st += [("BACKGROUND", (0, 0), (-1, 0), ink), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
        st += [("ALIGN", (c, 0), (c, -1), "RIGHT") for c in align_right]
        t.setStyle(TableStyle(st))
        return t

    tot, em = manifest["totals"], manifest["emissions"]
    story = [Paragraph("Carbon trading audit report", h1),
             Paragraph(f"<b>{esc(manifest['est_name'])}</b> (establishment {manifest['est_id']}) &middot; {manifest['period_start']} to {manifest['period_end']} &middot; "
                       f"generated {manifest['generated_at']}", body), Spacer(1, 6)]
    summary = [["Trades", "Credits sold", "Credits bought", "Value sold", "Value bought"],
               [str(tot["trades"]), f"{tot['credits_sold']:,.2f}", f"{tot['credits_bought']:,.2f}", f"{tot['value_sold']:,.2f}", f"{tot['value_bought']:,.2f}"]]
    story += [tbl(summary, [40 * mm] * 5, align_right=(0, 1, 2, 3, 4))]
    if em:
        story += [Spacer(1, 4), Paragraph((f"Emissions in {em['year']}" if em.get("year") else "Emissions to date") + f": {em['actual_emission_kg']:,.0f} kg CO2 against an allowed limit of {em['allowed_limit_kg']:,.0f} kg.", body)]
    story += [Paragraph("Trades", h2)]
    rows = [["Block", "Date", "Side", "Counterparty", "Credits", "Price", "Total", "Leaf hash (SHA-256, first 16)"]]
    for r in records[:2000]:
        cp = r["buyer_name"] if r["side"] == "sell" else r["seller_name"]
        rows.append([str(r["block_id"]), str(r["created_at"])[:10], r["side"], Paragraph(esc(cp), ParagraphStyle("c", parent=body, fontSize=8, leading=9)),
                     f"{r['credit_amount']:,.2f}", f"{r['price_per_credit']:,.2f}", f"{r['total_amount']:,.2f}", r["leaf"][:16]])
    if len(rows) == 1:
        rows.append(["", "", "", "No ledgered trades in this period", "", "", "", ""])
    story += [tbl(rows, [16 * mm, 24 * mm, 14 * mm, 70 * mm, 28 * mm, 24 * mm, 30 * mm, 42 * mm], align_right=(4, 5, 6))]
    if len(records) > 2000:
        story += [Paragraph(f"Only the first 2000 of {len(records)} trades are printed; the signed root covers all of them.", body)]
    att = [Paragraph("Attestation", h2),
           tbl([["Ledger head", f"block {manifest['ledger_head_block']}"], ["Head hash", Paragraph(manifest["ledger_head_hash"], mono)],
                ["Chain verified at issue", "yes" if manifest["ledger_ok"] else "NO - the ledger did not verify when this report was issued"],
                ["Records covered", str(manifest["record_count"])], ["Merkle root", Paragraph(manifest["merkle_root"], mono)],
                ["Signature", f"{signature['alg']}" + (f" (key {signature['kid']})" if signature.get("kid") else "")],
                ["Signature value", Paragraph(signature["sig"], mono)], ["Report id", Paragraph(manifest["report_uid"], mono)]],
               [42 * mm, 200 * mm], head=False),
           Spacer(1, 4),
           Paragraph("<b>How to verify.</b> The signed manifest is embedded in this file's metadata. POST the PDF (or the manifest JSON) to "
                     "<font face='Courier'>/api/v1/audit/verify</font>; signed-in users entitled to this establishment also get a comparison against the live ledger. "
                     "Each printed row's leaf hash is SHA-256(0x00 || \"block|hash|payload\"); a path from it to the Merkle root can be requested from "
                     "<font face='Courier'>/api/v1/audit/proof</font> and checked offline. This report proves the ledger recorded these trades and has not been "
                     "altered since; it does not prove the trades are economically genuine.", body)]
    if public_key and public_key.get("public_key"):
        att.insert(2, tbl([["Public key (Ed25519, base64)", Paragraph(public_key["public_key"], mono)]], [42 * mm, 200 * mm], head=False))
    story += [KeepTogether(att)]

    def footer(canvas, d):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(grey)
        canvas.drawString(14 * mm, 9 * mm, f"CarbonX audit report {manifest['report_uid'][:12]} - root {manifest['merkle_root'][:16]}...")
        canvas.drawRightString(landscape(A4)[0] - 14 * mm, 9 * mm, f"Page {d.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
