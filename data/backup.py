"""Consistent backup of the database, safe while the app is running.

    python3 data/backup.py                      # -> backups/cc_YYYYmmdd_HHMMSS.db
    python3 data/backup.py --db /var/data/cc.db --out /tmp/snap.db

Uses SQLite's online backup API (a plain file copy of a live WAL database can be inconsistent), then checks
the copy: PRAGMA integrity_check and the trade-ledger hash chain. It prints the ledger HEAD HASH: save it
somewhere outside the database. That is what lets you prove later that history was not rewritten.

Restore = stop the app, copy the backup over the database file, start the app.

PostgreSQL (CARBONX_DB / --db is a postgresql:// URL): runs `pg_dump --format=custom` (the client tools must be installed;
version >= the server's), writes a restorable archive, and checks the LIVE ledger chain the same way. Restore with
    pg_restore --clean --if-exists --no-owner --dbname=<url> <archive>
"""
import argparse
import os
import shutil
import sqlite3
import subprocess
import sys
from datetime import datetime
from urllib.parse import urlsplit, urlunsplit

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from app import dialect  # noqa: E402
from app.db import connect  # noqa: E402
from app.services import ledger  # noqa: E402


def backup_postgres(url, dst, force=False):
    """pg_dump to `dst`, then verify the live ledger. The password never appears on the command line."""
    exe = shutil.which("pg_dump")
    if exe is None:
        raise SystemExit("pg_dump not found: install the PostgreSQL client tools (postgresql-client), same major version as the server or newer.")
    if os.path.exists(dst) and not force:
        raise SystemExit(f"{dst} already exists (use --force to overwrite).")
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    parts = urlsplit(dialect.normalize(url))
    env = dict(os.environ)
    if parts.password:
        env["PGPASSWORD"] = parts.password
    netloc = parts.hostname or ""
    if parts.port:
        netloc += ":%d" % parts.port
    if parts.username:
        netloc = parts.username + "@" + netloc
    clean = urlunsplit((parts.scheme, netloc, parts.path, parts.query, ""))
    r = subprocess.run([exe, "--format=custom", "--no-owner", "--no-privileges", "--file", dst, "--dbname", clean],
                       env=env, capture_output=True, text=True)
    if r.returncode != 0:
        if os.path.exists(dst):
            os.remove(dst)
        raise SystemExit("pg_dump failed: " + (r.stderr.strip() or "unknown error")[:500])
    conn = connect(url)
    try:
        chain = ledger.verify_chain(conn)
    finally:
        conn.close()
    return {"path": dst, "bytes": os.path.getsize(dst), "integrity": "ok", "ledger": chain}


def backup(src, dst, force=False):
    if dialect.is_url(src):
        return backup_postgres(src, dst, force)
    if not os.path.exists(src) or os.path.getsize(src) == 0:
        raise SystemExit(f"{src} does not exist or is empty.")
    if os.path.exists(dst) and not force:
        raise SystemExit(f"{dst} already exists (use --force to overwrite).")
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    if os.path.exists(dst):
        os.remove(dst)

    source = sqlite3.connect(src)
    target = sqlite3.connect(dst)
    try:
        source.backup(target)
    finally:
        target.close()
        source.close()

    check = connect(dst)
    try:
        integrity = check.execute("PRAGMA integrity_check").fetchone()[0]
        has_chain = check.execute("SELECT 1 FROM sqlite_master WHERE name = 'Trade_Block'").fetchone()
        chain = ledger.verify_chain(check) if has_chain else {"ok": True, "blocks": 0, "head": ledger.GENESIS, "problems": []}
    finally:
        check.close()
    return {"path": dst, "bytes": os.path.getsize(dst), "integrity": integrity, "ledger": chain}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=os.environ.get("CARBONX_DB") or os.environ.get("DATABASE_URL") or os.path.join(ROOT, "cc.db"))
    ap.add_argument("--out", default=None, help="default: backups/cc_<time>.db (SQLite) or .dump (PostgreSQL)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    out = a.out or os.path.join(ROOT, "backups", f"cc_{stamp}." + ("dump" if dialect.is_url(a.db) else "db"))
    r = backup(a.db, out, a.force)
    print(f"Backup written: {r['path']} ({r['bytes']:,} bytes)")
    print(f"  integrity check : {r['integrity']}")
    ch = r["ledger"]
    print(f"  trade ledger    : {'OK' if ch['ok'] else 'PROBLEMS'} - {ch['blocks']} block(s)")
    print(f"  ledger head hash: {ch['head']}   <- record this somewhere outside the database")
    if r["integrity"] != "ok" or not ch["ok"]:
        print("  !! the copy has problems:", ch["problems"][:3])
        sys.exit(1)


if __name__ == "__main__":
    main()
