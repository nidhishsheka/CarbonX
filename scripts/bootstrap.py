"""Prepare the database before the web server starts. Safe to run on every boot.

CARBONX_DB     path of the SQLite file (default: cc.db in the project root) OR a PostgreSQL URL
               (postgresql://user:password@host:5432/dbname). DATABASE_URL is used if CARBONX_DB is not set.
CARBONX_SEED   what to create when the file is missing or empty:
                 empty (default)  schema + reference data + the admin user; no establishments (real use)
                 demo             plus the small demo dataset
                 sim              plus 60 days of SIMULATED trading and 18 months of emissions (live demos)
ADMIN_USERNAME / ADMIN_PASSWORD   credentials for the admin user (password: at least 12 characters).
                 If unset, a random password is generated and printed ONCE to the log.
CARBONX_SIM_DAYS  length of the simulated market (default 60)

An existing, non-empty database is never touched.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "data"))

MIN_ADMIN_PASSWORD = 12


def _has_schema(path):
    from app import dialect
    from app.db import connect
    if not dialect.is_url(path) and (not os.path.exists(path) or os.path.getsize(path) == 0):
        return False
    conn = connect(path)
    try:
        return dialect.table_exists(conn, "Establishment")
    finally:
        conn.close()


def ensure_database(path, mode="empty", admin_user=None, admin_password=None, sim_days=60):
    """Returns 'existing' or the mode that was created, and prints the generated admin password once."""
    if _has_schema(path):
        return "existing"
    if mode not in ("empty", "demo", "sim"):
        raise SystemExit(f"CARBONX_SEED must be empty, demo or sim (got {mode!r})")
    if admin_password is not None and len(admin_password) < MIN_ADMIN_PASSWORD:
        raise SystemExit(f"ADMIN_PASSWORD must be at least {MIN_ADMIN_PASSWORD} characters.")

    from app import dialect
    if not dialect.is_url(path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if admin_user:
        os.environ["ADMIN_USERNAME"] = admin_user

    if mode == "sim":
        import simulate
        res = simulate.run(path, days=sim_days, force=True, admin_password=admin_password)
        user, generated = res["admin"]
        if res["invariant_problems"]:
            raise SystemExit(f"simulated books are inconsistent: {res['invariant_problems'][:3]}")
    else:
        import seed
        user, generated = seed.build(path, demo=(mode == "demo"), force=True, admin_password=admin_password)

    print(f"[bootstrap] created {dialect.redact(path)} ({mode}); admin user: {user}")
    if generated:
        print(f"[bootstrap] generated admin password (shown once): {generated}")
    return mode


def main():
    path = os.environ.get("CARBONX_DB") or os.environ.get("DATABASE_URL") or os.path.join(ROOT, "cc.db")
    result = ensure_database(
        path, os.environ.get("CARBONX_SEED", "empty").strip().lower(),
        admin_user=os.environ.get("ADMIN_USERNAME"), admin_password=os.environ.get("ADMIN_PASSWORD") or None,
        sim_days=int(os.environ.get("CARBONX_SIM_DAYS", "60")))
    if result == "existing":
        from app import dialect
        print(f"[bootstrap] using existing database {dialect.redact(path)}")


if __name__ == "__main__":
    main()
