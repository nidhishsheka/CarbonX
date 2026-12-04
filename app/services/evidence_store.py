"""Optional storage of the evidence document itself, beside its fingerprint.

The fingerprint (Calc_Evidence.sha256) stays the record that counts. Storing the file as well lets a reviewer open exactly what the company
attached instead of asking for it. Files are content-addressed (named by their own SHA-256, so the same document is stored once), the server
computes the hash itself rather than trusting the browser, the type is recognised from the file's first bytes (not its name), and every read
re-hashes the file, so a file altered on disk is refused rather than served. Only PDF, PNG, JPEG, plain text/CSV and Word/Excel files are kept.
"""
import hashlib
import os

from . import emission_calc as EC

MAX_BYTES = 5 * 1024 * 1024


class EvidenceFileError(EC.ReviewError):
    """A refused upload or read (safe to show to the user)."""


_ZIP_EXT = {".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}


def sniff(data, filename=""):
    """-> mime type from the content itself, or raise. A name only chooses between kinds that share a signature (zip) or are plain text."""
    if not data:
        raise EvidenceFileError("the file is empty")
    if len(data) > MAX_BYTES:
        raise EvidenceFileError(f"the file is larger than {MAX_BYTES // (1024 * 1024)} MB")
    ext = os.path.splitext(str(filename).lower())[1]
    if data.startswith(b"%PDF-"):
        return "application/pdf"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"PK\x03\x04") and ext in _ZIP_EXT:
        return _ZIP_EXT[ext]
    if not any(b < 32 and b not in (9, 10, 13) for b in data[:4096]):          # text has no control characters other than tab and line breaks
        try:
            data.decode("utf-8")
            return "text/csv" if ext == ".csv" else "text/plain"
        except UnicodeDecodeError:
            pass
    raise EvidenceFileError("only PDF, PNG, JPEG, text/CSV, Word and Excel files can be stored")


def _path(base, digest):
    return os.path.join(base, digest[:2], digest)


def store(base, data):
    """Write the bytes under their SHA-256 (once) and return the digest."""
    digest = hashlib.sha256(data).hexdigest()
    path = _path(base, digest)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    return digest


def load(base, digest):
    """The stored bytes, re-hashed: a missing or altered file raises instead of being served."""
    path = _path(base, digest)
    try:
        with open(path, "rb") as f:
            data = f.read(MAX_BYTES + 1)
    except OSError:
        raise EvidenceFileError("the stored file is not available (only its fingerprint is on record)")
    if hashlib.sha256(data).hexdigest() != digest:
        raise EvidenceFileError("the stored file no longer matches its fingerprint and was not served")
    return data


def attach_file(conn, base, calc_id, description, filename, data, attached_by):
    """Store a document and attach it to a figure as evidence. The caller commits. Returns the evidence id."""
    filename = " ".join(str(filename or "document").split())[:120] or "document"
    mime = sniff(data, filename)
    digest = hashlib.sha256(data).hexdigest()
    eid = EC.attach_evidence(conn, calc_id, (description or "").strip() or filename, digest, attached_by)     # validates before anything is written
    store(base, data)
    conn.execute("INSERT INTO Evidence_File (evidence_id, sha256, filename, mime, size_bytes) VALUES (?,?,?,?,?)", (eid, digest, filename, mime, len(data)))
    return eid


def file_of(conn, evidence_id):
    return conn.execute("SELECT f.*, e.calc_id FROM Evidence_File f JOIN Calc_Evidence e ON e.evidence_id = f.evidence_id WHERE f.evidence_id = ?", (evidence_id,)).fetchone()
