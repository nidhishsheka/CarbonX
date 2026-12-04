"""Copy a SQLite CarbonX database into PostgreSQL, then PROVE the copy is the same ledger.

    python3 data/migrate_to_postgres.py --from cc.db --to postgresql://user:password@host:5432/dbname

What it does, in order:
  1. refuses a target that already has CarbonX tables (unless --force, which DROPS them);
  2. creates the schema with the application's own migration (tables, views, triggers, schema fingerprint);
  3. switches the triggers off for the copy (they would re-create ledger rows and emission records that are
     already in the data), copies every table in foreign-key order with its ids, switches them back on;
  4. moves each identity sequence past the largest id, so the next INSERT does not collide;
  5. verifies, and exits non-zero if anything differs:
        * row counts, table by table
        * the trade-ledger hash chain on the new database (every block re-hashed)
        * the ledger HEAD HASH and the RFC-6962 Merkle ROOT are byte-identical to the source.
     Those two are the point: they are computed over canonical text, not over storage, so an honest copy reproduces
     them exactly, and a copy that lost, reordered or altered a trade cannot.

The source is opened read-only and is never modified.
"""
import argparse
import os
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from app import dialect  # noqa: E402
from app.chain import ledgertree  # noqa: E402
from app.db import connect, migrate_postgres  # noqa: E402
from app.dialect import pgschema  # noqa: E402
from app.services import ledger  # noqa: E402

SKIP = {"Schema_Meta"}
BATCH = 500


def _source(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        raise SystemExit(f"source database not found or empty: {path}")
    conn = sqlite3.connect("file:%s?mode=ro" % os.path.abspath(path), uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _sqlite_tables(src):
    return [r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]


def _pg_tables(dst):
    return {r[0].lower(): r[0] for r in dst.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = current_schema() AND table_type = 'BASE TABLE'")}


def _fk_order(dst, tables):
    """Tables sorted so each comes after every table it references (from the PostgreSQL catalog)."""
    deps = {t: set() for t in tables}
    for r in dst.execute(
            "SELECT c.conrelid::regclass::text AS child, c.confrelid::regclass::text AS parent FROM pg_constraint c "
            "JOIN pg_namespace n ON n.oid = c.connamespace WHERE c.contype = 'f' AND n.nspname = current_schema()"):
        child, parent = r["child"].strip('"').lower(), r["parent"].strip('"').lower()
        if child in deps and parent in deps and child != parent:
            deps[child].add(parent)
    out, done = [], set()
    while len(out) < len(deps):
        ready = sorted(t for t in deps if t not in done and deps[t] <= done)
        if not ready:
            raise SystemExit("circular foreign keys between: " + ", ".join(sorted(set(deps) - done)))
        for t in ready:
            out.append(t)
            done.add(t)
    return out


def migrate(src_path, url, force=False, out=print):
    src = _source(src_path)
    dst = connect(url)
    try:
        if dialect.table_exists(dst, "Establishment"):
            if not force:
                raise SystemExit(f"{dialect.redact(url)} already has CarbonX tables (use --force to DROP them and start over).")
            out("  --force: dropping everything in the target schema")
            schema = dst.execute("SELECT current_schema()").fetchone()[0]
            dst.execute_raw('DROP SCHEMA IF EXISTS "%s" CASCADE; CREATE SCHEMA "%s"' % (schema, schema))

        out("1/5 creating the schema")
        pgschema.ensure_extensions(dst)
        import seed
        pgschema.load_script(dst, seed.read("schema_tables.sql"))             # tables and indexes only: no data
        pgschema.install_triggers(dst, "emission")                            # the trigger group the schema migration does not own
        migrate_postgres(dst, force=True)                                     # everything else, in order; records the schema fingerprint

        src_tables = _sqlite_tables(src)
        dst_tables = _pg_tables(dst)
        todo = [t for t in src_tables if t.lower() in dst_tables and t not in SKIP]
        missing = [t for t in src_tables if t.lower() not in dst_tables and t not in SKIP]
        if missing:
            out("  note: not in the PostgreSQL schema, skipped: " + ", ".join(missing))
        order = _fk_order(dst, [t.lower() for t in todo])
        by_lower = {t.lower(): t for t in todo}

        out("2/5 copying %d tables (triggers off)" % len(order))
        dst.commit()
        # the schema migration seeds a few rows (event-bus cursors); the source's own rows replace them
        dst.execute("TRUNCATE %s RESTART IDENTITY" % ", ".join(dst_tables[t] for t in order))
        dst.commit()
        for t in order:
            dst.execute_raw('ALTER TABLE "%s" DISABLE TRIGGER USER' % dst_tables[t])
        counts = {}
        try:
            for t in order:
                name = by_lower[t]
                cols = [d[0] for d in src.execute('SELECT * FROM "%s" LIMIT 0' % name).description]
                pg_cols = {r["name"].lower() for r in dst.execute("PRAGMA table_info(%s)" % dst_tables[t])}
                use = [c for c in cols if c.lower() in pg_cols]
                sql = "INSERT INTO %s (%s) VALUES (%s)" % (dst_tables[t], ", ".join(use), ", ".join("?" * len(use)))
                n, cur = 0, src.execute('SELECT %s FROM "%s"' % (", ".join('"%s"' % c for c in use), name))
                while True:
                    rows = cur.fetchmany(BATCH)
                    if not rows:
                        break
                    try:
                        dst.executemany(sql, [tuple(r) for r in rows])
                    except dialect.DatabaseError as e:
                        dst.rollback()
                        raise SystemExit(f"table {name}: PostgreSQL rejected a row ({e}). SQLite is more permissive about types "
                                         "than PostgreSQL; fix the value in the source and re-run.")
                    n += len(rows)
                counts[name] = n
                dst.commit()
        finally:
            dst.rollback()
            for t in order:
                dst.execute_raw('ALTER TABLE "%s" ENABLE TRIGGER USER' % dst_tables[t])

        out("3/5 moving identity sequences past the largest id")
        pgschema.sync_sequences(dst)
        dst.commit()

        out("4/5 verifying row counts")
        problems = []
        for t in order:
            name = by_lower[t]
            a = src.execute('SELECT COUNT(*) FROM "%s"' % name).fetchone()[0]
            b = dst.execute("SELECT COUNT(*) FROM %s" % dst_tables[t]).fetchone()[0]
            if a != b:
                problems.append(f"{name}: {a} rows in SQLite, {b} in PostgreSQL")

        out("5/5 verifying the ledger")
        sc, dc = ledger.verify_chain(src), ledger.verify_chain(dst)
        if not dc["ok"]:
            problems.append(f"ledger chain does not verify on PostgreSQL: {dc['problems'][:3]}")
        if sc["head"] != dc["head"]:
            problems.append(f"ledger head hash differs: {sc['head']} vs {dc['head']}")
        ss, ds = ledgertree.snapshot(src), ledgertree.snapshot(dst)
        key = lambda x: None if x is None else (x["root"], x["record_count"], x["head_block"])      # noqa: E731
        if key(ss) != key(ds):
            problems.append(f"Merkle root differs: {ss and ss["root"]} vs {ds and ds["root"]}")
        report = {"tables": len(order), "rows": sum(counts.values()), "ledger_blocks": dc["blocks"],
                  "head_hash": dc["head"], "merkle_root": ds["root"] if ds else "(empty ledger)", "problems": problems}
        return report
    finally:
        dst.close()
        src.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="src", required=True, help="path of the SQLite database")
    ap.add_argument("--to", dest="dst", default=os.environ.get("CARBONX_DB") or os.environ.get("DATABASE_URL"),
                    help="PostgreSQL URL (default: CARBONX_DB or DATABASE_URL)")
    ap.add_argument("--force", action="store_true", help="DROP existing CarbonX tables in the target first")
    a = ap.parse_args(argv)
    if not a.dst or not dialect.is_url(a.dst):
        raise SystemExit("--to must be a PostgreSQL URL (postgresql://user:password@host:5432/dbname)")
    print(f"Migrating {a.src} -> {dialect.redact(a.dst)}")
    r = migrate(a.src, a.dst, force=a.force)
    print(f"\n{r['tables']} tables, {r['rows']} rows, {r['ledger_blocks']} ledger blocks")
    print(f"ledger head hash : {r['head_hash']}")
    print(f"merkle root      : {r['merkle_root']}")
    if r["problems"]:
        print("\nPROBLEMS:")
        for p in r["problems"]:
            print("  - " + p)
        return 1
    print("\nOK: identical row counts, the chain verifies, and head hash and Merkle root match the source byte for byte.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
