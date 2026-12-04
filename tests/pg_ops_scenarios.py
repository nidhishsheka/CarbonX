"""Scenarios for tests/test_pg_ops.py. Run in a child process WITHOUT the test-suite's database virtualisation, because they
need a real SQLite file next to a real PostgreSQL URL.   python3 tests/pg_ops_scenarios.py <scenario> <admin_url> <workdir>"""
import json
import os
import subprocess
import sys
import threading
import uuid
from urllib.parse import urlsplit, urlunsplit

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(ROOT, "data")]
os.environ.setdefault("SECRET_KEY", "x" * 40)

import psycopg  # noqa: E402

from app import dialect  # noqa: E402
from app.db import connect, migrate_postgres  # noqa: E402
from app.dialect import pg  # noqa: E402
from app.services import ledger  # noqa: E402

ADMIN, WORK = sys.argv[2], sys.argv[3]
PW = "correct-horse-battery"


def fresh():
    name = "cxo_" + uuid.uuid4().hex[:12]
    with psycopg.connect(ADMIN, autocommit=True) as a:
        a.execute('CREATE DATABASE "%s"' % name)
    p = urlsplit(ADMIN)
    return name, urlunsplit((p.scheme, p.netloc, "/" + name, p.query, ""))


def drop(name, url=None):
    if url:
        pg.forget(url)
    with psycopg.connect(ADMIN, autocommit=True) as a:
        a.execute('DROP DATABASE IF EXISTS "%s" WITH (FORCE)' % name)


def sim_source():
    import simulate
    path = os.path.join(WORK, "src.db")
    simulate.run(path, days=6, seed_value=5, force=True, admin_password=PW)
    return path


def head(url):
    c = connect(url)
    try:
        v = ledger.verify_chain(c)
        return {"ok": v["ok"], "blocks": v["blocks"], "head": v["head"]}
    finally:
        c.close()


def s_migrate():
    import migrate_to_postgres as M
    src = sim_source()
    name, url = fresh()
    try:
        rep = M.migrate(src, url, out=lambda *_: None)
        refused = False
        try:
            M.migrate(src, url, out=lambda *_: None)
        except SystemExit:
            refused = True
        s = connect(src)
        want = ledger.verify_chain(s)
        s.close()
        again = M.migrate(src, url, force=True, out=lambda *_: None)
        # the copy keeps working: a new id does not collide with a copied one, and the append-only trigger came back
        c = connect(url)
        blocked = False
        try:
            c.execute("UPDATE Trade_Block SET payload = 'x' WHERE block_id = (SELECT MIN(block_id) FROM Trade_Block)")
            c.commit()
        except dialect.IntegrityError:
            blocked = True
            c.rollback()
        c.close()
        return {"problems": rep["problems"], "blocks": rep["ledger_blocks"], "want_blocks": want["blocks"], "head": rep["head_hash"],
                "want_head": want["head"], "refused_second": refused, "force_ok": again["problems"] == [], "append_only": blocked,
                "rows": rep["rows"]}
    finally:
        drop(name, url)


def s_seed_failure():
    import seed
    name, url = fresh()
    try:
        orig, seed.create_user = seed.create_user, lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
        try:
            seed.build(url, demo=True, force=False, admin_password=PW)
            raised = False
        except RuntimeError:
            raised = True
        finally:
            seed.create_user = orig
        c = connect(url)
        left = dialect.table_exists(c, "Establishment")
        c.close()
        seed.build(url, demo=False, force=False, admin_password=PW)                     # the same database is usable afterwards
        c = connect(url)
        ok = dialect.table_exists(c, "Establishment")
        refused = False
        c.close()
        try:
            seed.build(url, demo=False, force=False, admin_password=PW)
        except SystemExit:
            refused = True
        seed.build(url, demo=False, force=True, admin_password=PW)
        return {"raised": raised, "left_behind": left, "rebuilt": ok, "refused_existing": refused}
    finally:
        drop(name, url)


def s_fingerprint():
    import seed
    name, url = fresh()
    try:
        seed.build(url, demo=False, force=False, admin_password=PW)
        c = connect(url)
        out = {"current_is_noop": migrate_postgres(c) is False}
        c.execute("UPDATE Schema_Meta SET value = 'stale' WHERE key = 'fingerprint'")
        c.commit()
        out["stale_reruns"] = migrate_postgres(c) is True
        out["then_noop"] = migrate_postgres(c) is False
        c.execute("DELETE FROM Schema_Meta WHERE key = 'fingerprint'")
        c.commit()
        c.close()
        results, errors = [], []

        def boot():
            try:
                k = connect(url)
                results.append(migrate_postgres(k))
                k.close()
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))
        ts = [threading.Thread(target=boot) for _ in range(5)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        out.update(concurrent_errors=errors, ran=sum(1 for r in results if r), booted=len(results))
        c = connect(url)
        out["tables_ok"] = dialect.table_exists(c, "Trade_Block") and dialect.table_exists(c, "Establishment")
        out["fingerprint_set"] = c.execute("SELECT COUNT(*) FROM Schema_Meta WHERE key = 'fingerprint'").fetchone()[0] == 1
        c.close()
        return out
    finally:
        drop(name, url)


def s_backup():
    import backup
    import migrate_to_postgres as M
    src = sim_source()
    name, url = fresh()
    name2, url2 = fresh()
    try:
        M.migrate(src, url, out=lambda *_: None)
        dump = os.path.join(WORK, "b.dump")
        r = backup.backup(url, dump)
        try:
            backup.backup(url, dump)
            clobbered = True
        except SystemExit:
            clobbered = False
        r2 = subprocess.run(["pg_restore", "--no-owner", "--dbname", url2, dump], capture_output=True, text=True)
        a, b = head(url), head(url2)
        c = connect(url2)
        blocked = False
        try:
            c.execute("DELETE FROM Trade_Block")
            c.commit()
        except dialect.IntegrityError:
            blocked = True
            c.rollback()
        c.close()
        return {"integrity": r["integrity"], "ledger_ok": r["ledger"]["ok"], "refuses_overwrite": not clobbered, "restore_rc": r2.returncode,
                "restore_err": r2.stderr[-300:], "same_head": a == b and a["ok"], "blocks": b["blocks"], "append_only_after_restore": blocked}
    finally:
        drop(name, url)
        drop(name2, url2)


if __name__ == "__main__":
    print("RESULT " + json.dumps(globals()["s_" + sys.argv[1]]()))
