"""Stored evidence documents: the server fingerprints them itself, recognises the type from the bytes, serves only to people who may see the
figure, and refuses a file that no longer matches its fingerprint."""
import hashlib
import io
import os

import pytest

import seed
from app import create_app
from app.db import connect
from app.services import emission_calc as EC
from app.services import evidence_store as ES
from app.services.establishments import create_establishment

PDF = b"%PDF-1.4\n1 0 obj<<>>endobj\n%%EOF\n"
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 40


@pytest.fixture
def env(tmp_path):
    db = str(tmp_path / "ev.db")
    seed.build(db, demo=False, admin_user="admin", admin_password="admin-pass-123")
    c = connect(db)
    mine = create_establishment(c, "Doc Steel", "Steel", "Udupi", 5_000_000, 2022)
    theirs = create_establishment(c, "Doc Cement", "Cement", "Udupi", 5_000_000, 2022)
    for e in (mine, theirs):
        c.execute("INSERT INTO Activity_Data (est_id, source_id, quantity, period) VALUES (?, 3, 1000, '2026')", (e,))
        EC.sync(c, e)
    c.commit()
    cid = c.execute("SELECT calc_id FROM Emission_Calc WHERE est_id = ? ORDER BY calc_id LIMIT 1", (mine,)).fetchone()[0]
    other = c.execute("SELECT calc_id FROM Emission_Calc WHERE est_id = ? LIMIT 1", (theirs,)).fetchone()[0]
    c.close()
    store = str(tmp_path / "files")
    app = create_app({"DATABASE": db, "TESTING": True, "CSRF_ENABLED": False, "EVIDENCE_DIR": store})
    from app.auth import create_user
    c = connect(db)
    create_user(c, "docco", "password123", role="company", est_id=mine)
    create_user(c, "othco", "password123", role="company", est_id=theirs)
    c.commit()
    c.close()
    return dict(app=app, db=db, cid=cid, other=other, store=store)


def login(app, user, pw="password123"):
    c = app.test_client()
    assert c.post("/login", data={"username": user, "password": pw}).status_code == 302
    return c


def upload(c, calc_id, data, name="invoice.pdf", desc="March invoice"):
    return c.post(f"/accounting/{calc_id}/evidence-file", data={"description": desc, "document": (io.BytesIO(data), name)}, content_type="multipart/form-data")


# ------------------------------------------------------------------ the store
@pytest.mark.parametrize("data,name,mime", [(PDF, "a.pdf", "application/pdf"), (PNG, "a.png", "image/png"), (b"\xff\xd8\xff\xe0abc", "a.jpg", "image/jpeg"),
                                            (b"a,b\n1,2\n", "a.csv", "text/csv"), (b"hello", "notes.txt", "text/plain"), (b"PK\x03\x04zz", "a.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")])
def test_sniff_recognises_allowed_types_from_content(data, name, mime):
    assert ES.sniff(data, name) == mime


@pytest.mark.parametrize("data,name", [(b"", "a.pdf"), (b"MZ\x90\x00\x03\x00", "invoice.pdf"), (b"PK\x03\x04zz", "a.exe"), (b"\x00\x01\x02binary", "a.txt"),
                                       (b"<html><script>alert(1)</script></html>\xff\xfe", "x.html"), (b"x" * (ES.MAX_BYTES + 1), "big.txt")])
def test_sniff_refuses_everything_else_whatever_the_name_says(data, name):
    with pytest.raises(ES.EvidenceFileError):
        ES.sniff(data, name)


def test_store_is_content_addressed_and_load_rechecks_the_hash(tmp_path):
    base = str(tmp_path)
    d = ES.store(base, PDF)
    assert d == hashlib.sha256(PDF).hexdigest() and ES.store(base, PDF) == d and ES.load(base, d) == PDF
    with open(os.path.join(base, d[:2], d), "wb") as f:
        f.write(PDF + b"tampered")
    with pytest.raises(ES.EvidenceFileError, match="no longer matches"):
        ES.load(base, d)
    with pytest.raises(ES.EvidenceFileError, match="not available"):
        ES.load(base, "0" * 64)


# ------------------------------------------------------------------ the pages
def test_company_uploads_admin_downloads_and_sees_the_same_bytes(env):
    co = login(env["app"], "docco")
    assert upload(co, env["cid"], PDF).status_code == 302
    c = connect(env["db"])
    row = c.execute("SELECT e.evidence_id, e.sha256, f.filename, f.mime, f.size_bytes FROM Calc_Evidence e JOIN Evidence_File f USING (evidence_id) WHERE e.calc_id = ?", (env["cid"],)).fetchone()
    c.close()
    assert row["sha256"] == hashlib.sha256(PDF).hexdigest() and row["mime"] == "application/pdf" and row["size_bytes"] == len(PDF)
    ad = login(env["app"], "admin", "admin-pass-123")
    page = ad.get("/accounting/%d" % env["cid"]).get_data(as_text=True)
    assert "Download invoice.pdf" in page
    r = ad.get("/accounting/evidence/%d/file" % row["evidence_id"])
    assert r.status_code == 200 and r.data == PDF and r.mimetype == "application/pdf"
    assert "attachment" in r.headers["Content-Disposition"] and r.headers["X-Content-Type-Options"] == "nosniff" and "sandbox" in r.headers["Content-Security-Policy"]
    assert login(env["app"], "docco").get("/accounting/evidence/%d/file" % row["evidence_id"]).data == PDF           # the owner can open it too


def test_another_company_cannot_see_or_attach_to_the_figure(env):
    co = login(env["app"], "docco")
    upload(co, env["cid"], PDF)
    c = connect(env["db"])
    eid = c.execute("SELECT evidence_id FROM Evidence_File").fetchone()[0]
    c.close()
    other = login(env["app"], "othco")
    assert other.get("/accounting/evidence/%d/file" % eid).status_code == 404
    assert upload(other, env["cid"], PDF).status_code == 404
    assert env["app"].test_client().get("/accounting/evidence/%d/file" % eid).status_code in (302, 401)


def test_a_disguised_file_is_refused_and_nothing_is_recorded(env):
    co = login(env["app"], "docco")
    r = upload(co, env["cid"], b"MZ\x90\x00 pretending to be a pdf", "invoice.pdf")
    assert r.status_code == 302
    c = connect(env["db"])
    assert c.execute("SELECT COUNT(*) FROM Calc_Evidence").fetchone()[0] == 0 and c.execute("SELECT COUNT(*) FROM Evidence_File").fetchone()[0] == 0
    c.close()
    assert not os.path.exists(env["store"]) or not any(files for _, _, files in os.walk(env["store"]))


def test_a_file_changed_on_disk_is_not_served(env):
    co = login(env["app"], "docco")
    upload(co, env["cid"], PDF)
    d = hashlib.sha256(PDF).hexdigest()
    with open(os.path.join(env["store"], d[:2], d), "ab") as f:
        f.write(b"x")
    c = connect(env["db"])
    eid = c.execute("SELECT evidence_id FROM Evidence_File").fetchone()[0]
    c.close()
    r = co.get("/accounting/evidence/%d/file" % eid, follow_redirects=True)
    assert b"no longer matches" in r.data and r.mimetype == "text/html"


def test_a_stored_document_counts_as_evidence_for_verification(env):
    co = login(env["app"], "docco")
    upload(co, env["cid"], PNG, "photo.png", "Meter photo")
    ad = login(env["app"], "admin", "admin-pass-123")
    ad.post("/accounting/%d/review" % env["cid"], data={"decision": "verified", "note": "seen"})
    c = connect(env["db"])
    assert c.execute("SELECT verification_status FROM Emission_Calc WHERE calc_id = ?", (env["cid"],)).fetchone()[0] == "verified"
    c.close()


def test_big_uploads_are_only_allowed_on_the_document_route(env):
    co = login(env["app"], "docco")
    big = b"a" * 2_000_000                                                 # over the 1 MB default, under 5 MB
    assert upload(co, env["cid"], big, "big.txt").status_code == 302
    r = co.post("/accounting/%d/evidence" % env["cid"], data={"description": "x", "sha256": "ab" * 32, "pad": "a" * 1_200_000})
    assert r.status_code == 413
    too_big = b"a" * (ES.MAX_BYTES + 400_000)
    assert upload(co, env["cid"], too_big, "huge.txt").status_code == 413


def test_evidence_files_are_append_only(env):
    co = login(env["app"], "docco")
    upload(co, env["cid"], PDF)
    c = connect(env["db"])
    for sql in ("UPDATE Evidence_File SET filename = 'x'", "DELETE FROM Evidence_File"):
        with pytest.raises(Exception, match="append-only"):
            c.execute(sql)
            c.commit()
        c.rollback()
    c.close()
