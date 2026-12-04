"""Create a fresh CarbonX database.

    python data/seed.py              # schema + reference data (+ admin user)
    python data/seed.py --demo       # ...plus demo establishments, trades, listings
    python data/seed.py --db my.db --force

Admin credentials come from ADMIN_USERNAME / ADMIN_PASSWORD; if no password is
given a random one is generated and printed ONCE.
"""
import argparse
import os
import secrets
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from app import dialect  # noqa: E402
from app.auth import create_user, get_user_by_name  # noqa: E402
from app.db import (connect, ensure_auth_tables, ensure_calc_schema, ensure_ledger, ensure_lifecycle, ensure_ops_schema, ensure_platform_schema,  # noqa: E402
                    ensure_report_logic, ensure_trading_schema, migrate_postgres)
from app.dialect import pgschema  # noqa: E402


def read(name):
    with open(os.path.join(HERE, name)) as f:
        return f.read()


def _is_empty_db(path):
    """True for a 0-byte file or a SQLite file with no tables (e.g. left by an earlier failed start)."""
    if os.path.getsize(path) == 0:
        return True
    conn = connect(path)
    try:
        return not dialect.table_exists(conn, "Establishment") and conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table'").fetchone()[0] == 0
    finally:
        conn.close()


def reset_postgres_schema(conn):
    """Drop everything in the database's current schema (tables, views, functions). Destructive: only with --force."""
    schema = conn.execute("SELECT current_schema()").fetchone()[0]
    conn.execute_raw('DROP SCHEMA IF EXISTS "%s" CASCADE; CREATE SCHEMA "%s"' % (schema, schema))


def _build_postgres(url, demo, force, admin_user, admin_password):
    """Same steps as the SQLite build, in the same order (data first, triggers last so loading does not fire them)."""
    conn = connect(url)
    try:
        exists = dialect.table_exists(conn, "Establishment")
        if exists and not force:
            raise SystemExit(f"{dialect.redact(url)} already has data (use --force to rebuild it: this DROPS every table).")
        if exists:
            reset_postgres_schema(conn)
        pgschema.ensure_extensions(conn)
        try:
            pgschema.load_script(conn, read("schema_tables.sql"), read("reference.sql"), *([read("demo.sql")] if demo else []))
            pgschema.sync_sequences(conn)
            pgschema.install_triggers(conn, "emission")      # schema_logic.sql's two triggers; the wallet one comes with the migration
            ensure_report_logic(conn)
            migrate_postgres(conn, force=True)               # every ensure_* in order; records the schema fingerprint
            if get_user_by_name(conn, admin_user) is None:
                create_user(conn, admin_user, admin_password, role="admin")
            conn.commit()
        except BaseException:
            conn.rollback()
            if not exists or force:
                reset_postgres_schema(conn)                  # never leave a half-built database behind
            raise
    finally:
        conn.close()


def build(db_path, demo=False, force=False, admin_user=None, admin_password=None):
    admin_user = admin_user or os.environ.get("ADMIN_USERNAME", "admin")
    admin_password = admin_password or os.environ.get("ADMIN_PASSWORD")
    generated = None
    if not admin_password:
        admin_password = generated = secrets.token_urlsafe(12)

    if dialect.is_url(db_path):
        _build_postgres(db_path, demo, force, admin_user, admin_password)
        return admin_user, generated

    if os.path.exists(db_path) and not (force or _is_empty_db(db_path)):
        raise SystemExit(f"{db_path} already has data (use --force to rebuild it).")

    # Build in a temp file and swap it in only on success, so a failure
    # never leaves a half-built database behind.
    tmp_path = db_path + ".building"
    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    conn = connect(tmp_path)            # same interface as the app; services read columns by name
    conn.execute("PRAGMA foreign_keys = OFF")        # the seed scripts list tables alphabetically, children before parents
    try:
        conn.executescript(read("schema_tables.sql"))
        conn.executescript(read("reference.sql"))
        if demo:
            conn.executescript(read("demo.sql"))
        # triggers/views last, so loading data above doesn't fire them
        conn.executescript(read("schema_logic.sql"))
        ensure_report_logic(conn)
        ensure_auth_tables(conn)
        ensure_trading_schema(conn)
        ensure_ops_schema(conn)
        ensure_calc_schema(conn)
        ensure_lifecycle(conn)
        ensure_ledger(conn)
        ensure_platform_schema(conn)
        if get_user_by_name(conn, admin_user) is None:
            create_user(conn, admin_user, admin_password, role="admin")
        conn.commit()
    except BaseException:
        conn.close()
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    conn.close()
    for suffix in ("-wal", "-shm"):      # a stale WAL beside a replaced DB file would corrupt it
        if os.path.exists(db_path + suffix):
            os.remove(db_path + suffix)
    os.replace(tmp_path, db_path)
    return admin_user, generated


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.environ.get("CARBONX_DB", os.path.join(ROOT, "cc.db")))
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    user, pw = build(a.db, demo=a.demo, force=a.force)
    print(f"Created {dialect.redact(a.db)}" + (" with demo data" if a.demo else ""))
    print(f"Admin user: {user}")
    if pw:
        print(f"Generated admin password (shown once): {pw}")
