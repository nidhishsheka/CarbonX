"""The PostgreSQL connection wrapper (app/dialect/pg.py), against a real server.

    CARBONX_TEST_PG=postgresql://postgres@127.0.0.1:5432/postgres python3 -m pytest tests/test_dialect_pg.py

Skipped when no server is configured. Each test gets an empty throw-away database.
"""
import os
import threading
import time
import uuid

import pytest

psycopg = pytest.importorskip("psycopg")

ADMIN = os.environ.get("CARBONX_TEST_PG")
pytestmark = pytest.mark.skipif(not ADMIN, reason="set CARBONX_TEST_PG to a PostgreSQL admin URL to run")

from app import dialect  # noqa: E402
from app.dialect import pg, pgschema  # noqa: E402


@pytest.fixture
def url():
    from urllib.parse import urlsplit, urlunsplit
    name = "cxd_" + uuid.uuid4().hex[:12]
    with psycopg.connect(ADMIN, autocommit=True) as a:
        a.execute('CREATE DATABASE "%s"' % name)
    p = urlsplit(ADMIN)
    u = urlunsplit((p.scheme, p.netloc, "/" + name, p.query, ""))
    yield u
    pg.forget(u)
    with psycopg.connect(ADMIN, autocommit=True) as a:
        a.execute('DROP DATABASE IF EXISTS "%s" WITH (FORCE)' % name)


@pytest.fixture
def c(url):
    conn = dialect.connect(url)
    conn.executescript("""
        CREATE TABLE T (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, n INTEGER, x REAL, flag INTEGER DEFAULT 0);
        CREATE TABLE U (k TEXT PRIMARY KEY, v INTEGER);
        CREATE TABLE P (a INTEGER, b INTEGER, PRIMARY KEY (a, b));
    """)
    yield conn
    conn.close()


# ------------------------------------------------------------------------------------------------------ rows
def test_rows_support_index_name_keys_and_dict(c):
    c.execute("INSERT INTO T (name, n, x) VALUES (?, ?, ?)", ("a", 3, 1.5))
    r = c.execute("SELECT id, name, n, x FROM T").fetchone()
    assert r[1] == "a" and r["name"] == "a" and r["NAME"] == "a"
    assert r.keys() == ["id", "name", "n", "x"]
    assert dict(r) == {"id": r[0], "name": "a", "n": 3, "x": 1.5}
    assert r[1:3] == ("a", 3) and len(r) == 4 and list(r)[1] == "a"


def test_missing_column_is_an_indexerror_like_sqlite(c):
    c.execute("INSERT INTO T (name) VALUES ('a')")
    with pytest.raises(IndexError):
        c.execute("SELECT name FROM T").fetchone()["nope"]


def test_rows_compare_like_tuples(c):
    c.execute("INSERT INTO T (name, n) VALUES ('a', 1)")
    assert c.execute("SELECT name, n FROM T").fetchone() == ("a", 1)


# ----------------------------------------------------------------------------------------------- value typing
def test_numeric_results_look_like_sqlite_dynamic_types(c):
    c.executemany("INSERT INTO T (name, n, x) VALUES (?, ?, ?)", [("a", 1, 0.5), ("b", 2, 0.25), ("c", 4, None)])
    r = c.execute("SELECT SUM(n), SUM(x), ROUND(AVG(n), 2), COUNT(*), MAX(n), 3 FROM T").fetchone()
    assert c.execute("SELECT MAX(n, 3) FROM T WHERE n = 1").fetchone()[0] == 3
    assert r[0] == 7 and isinstance(r[0], int)               # SUM of integers stays an integer
    assert r[1] == 0.75 and isinstance(r[1], float)
    assert isinstance(r[2], float) and r[2] == 2.33
    assert r[3] == 3 and r[4] == 4


def test_booleans_come_back_as_ints_and_bool_params_go_in_as_ints(c):
    assert c.execute("SELECT (1 < 2), (2 < 1)").fetchone() == (1, 0)
    c.execute("INSERT INTO T (name, flag) VALUES (?, ?)", ("a", True))
    assert c.execute("SELECT flag FROM T").fetchone()[0] == 1


def test_numpy_scalars_are_accepted_as_parameters(c):
    np = pytest.importorskip("numpy")
    c.execute("INSERT INTO T (name, n, x) VALUES (?, ?, ?)", ("a", np.int64(5), np.float64(2.5)))
    assert tuple(c.execute("SELECT n, x FROM T").fetchone()) == (5, 2.5)


def test_percent_signs_in_sql_and_data_survive_placeholder_handling(c):
    c.execute("INSERT INTO T (name) VALUES (?)", ("100% sure",))
    assert c.execute("SELECT name FROM T WHERE name LIKE '%\\%%' AND name = ?", ("100% sure",)).fetchone()[0] == "100% sure"
    assert c.execute("SELECT '50%' || ?", ("x",)).fetchone()[0] == "50%x"
    assert c.execute("SELECT '50%'").fetchone()[0] == "50%"


def test_like_ignores_ascii_case_like_sqlite(c):
    c.execute("INSERT INTO T (name) VALUES ('Alice')")
    assert c.execute("SELECT COUNT(*) FROM T WHERE name LIKE ?", ("ali%",)).fetchone()[0] == 1


def test_text_timestamps_have_the_sqlite_format(c):
    c.execute("CREATE TABLE E (at TEXT DEFAULT CURRENT_TIMESTAMP)")
    c.execute("INSERT INTO E DEFAULT VALUES")
    at = c.execute("SELECT at FROM E").fetchone()[0]
    assert len(at) == 19 and at[4] == "-" and at[10] == " " and at[13] == ":"


# ------------------------------------------------------------------------------------------------- transactions
def test_implicit_transactions_follow_the_sqlite3_module(c):
    assert not c.in_transaction
    c.execute("SELECT 1")
    assert not c.in_transaction                              # a read opens nothing
    c.execute("INSERT INTO U VALUES ('a', 1)")
    assert c.in_transaction                                  # first write opens one
    c.commit()
    assert not c.in_transaction
    c.execute("INSERT INTO U VALUES ('b', 1)")
    c.rollback()
    assert c.execute("SELECT COUNT(*) FROM U").fetchone()[0] == 1


def test_uncommitted_work_is_invisible_to_other_connections_and_close_rolls_it_back(c, url):
    c.execute("INSERT INTO U VALUES ('a', 1)")
    other = dialect.connect(url)
    assert other.execute("SELECT COUNT(*) FROM U").fetchone()[0] == 0
    other.close()
    c.close()                                                # returns to the pool after ROLLBACK
    again = dialect.connect(url)
    assert again.execute("SELECT COUNT(*) FROM U").fetchone()[0] == 0 and not again.in_transaction
    again.close()


def test_a_failed_statement_aborts_the_transaction_until_rollback(c):
    c.execute("INSERT INTO U VALUES ('a', 1)")
    with pytest.raises(dialect.IntegrityError):
        c.execute("INSERT INTO U VALUES ('a', 2)")
    with pytest.raises(dialect.DatabaseError):               # PostgreSQL semantics, documented in pg.py
        c.execute("SELECT 1")
    c.rollback()
    assert c.execute("SELECT 1").fetchone()[0] == 1


def test_context_manager_commits_or_rolls_back(c):
    with c:
        c.execute("INSERT INTO U VALUES ('a', 1)")
    assert not c.in_transaction
    with pytest.raises(RuntimeError):
        with c:
            c.execute("INSERT INTO U VALUES ('b', 1)")
            raise RuntimeError("boom")
    assert c.execute("SELECT COUNT(*) FROM U").fetchone()[0] == 1


def test_raw_begin_immediate_is_refused(c):
    with pytest.raises(dialect.OperationalError, match="begin_write"):
        c.execute("BEGIN IMMEDIATE")


def test_plain_begin_and_commit_statements_work(c):
    c.execute("BEGIN")
    assert c.in_transaction
    c.execute("INSERT INTO U VALUES ('a', 1)")
    c.execute("COMMIT")
    assert not c.in_transaction and c.execute("SELECT COUNT(*) FROM U").fetchone()[0] == 1


def test_executescript_is_atomic(c):
    with pytest.raises(dialect.DatabaseError):
        c.executescript("INSERT INTO U VALUES ('a', 1); INSERT INTO U VALUES ('a', 2);")
    assert c.execute("SELECT COUNT(*) FROM U").fetchone()[0] == 0
    c.executescript("INSERT INTO U VALUES ('a', 1); INSERT INTO U VALUES ('b', 2);")
    assert c.execute("SELECT COUNT(*) FROM U").fetchone()[0] == 2


# ------------------------------------------------------------------------------------------------- write locks
def test_begin_write_takes_a_named_lock_and_commit_releases_it(c, url):
    c.begin_write("ledger")
    assert c.in_transaction
    other = dialect.connect(url, timeout=0.2)
    t0 = time.monotonic()
    with pytest.raises(pg.Busy):
        other.begin_write("ledger")
    assert 0.15 < time.monotonic() - t0 < 3
    assert not other.in_transaction                          # the failed attempt left nothing open
    other.begin_write("something-else")                      # a different name does not contend
    other.rollback()
    c.commit()
    other.begin_write("ledger")                              # released
    other.rollback()
    other.close()


def test_busy_is_recognised_by_is_busy(c, url):
    c.begin_write("x")
    other = dialect.connect(url, timeout=0.1)
    try:
        other.begin_write("x")
    except dialect.OperationalError as e:
        assert dialect.is_busy(e)
    else:
        raise AssertionError("expected Busy")
    finally:
        other.close()
        c.rollback()


def test_begin_write_serialises_read_modify_write_across_threads(url):
    setup = dialect.connect(url)
    setup.executescript("CREATE TABLE Counter (id INTEGER PRIMARY KEY, n INTEGER NOT NULL); INSERT INTO Counter VALUES (1, 0);")
    setup.close()

    def bump():
        conn = dialect.connect(url, timeout=20)
        try:
            for _ in range(15):
                conn.begin_write("counter")
                n = conn.execute("SELECT n FROM Counter WHERE id = 1").fetchone()[0]
                conn.execute("UPDATE Counter SET n = ? WHERE id = 1", (n + 1,))
                conn.commit()
        finally:
            conn.close()

    threads = [threading.Thread(target=bump) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    check = dialect.connect(url)
    assert check.execute("SELECT n FROM Counter").fetchone()[0] == 60          # no lost updates
    check.close()


def test_begin_write_inside_a_transaction_is_an_error(c):
    c.execute("INSERT INTO U VALUES ('a', 1)")
    with pytest.raises(dialect.OperationalError):
        c.begin_write("x")


def test_lock_keys_are_stable_and_distinct():
    assert pgschema.lock_key("ledger") == pgschema.lock_key("ledger")
    assert pgschema.lock_key("ledger") != pgschema.lock_key("events")
    assert -2**63 <= pgschema.lock_key("anything") < 2**63


# ---------------------------------------------------------------------------------------------------- lastrowid
def test_lastrowid_is_the_inserted_primary_key(c):
    a = c.execute("INSERT INTO T (name) VALUES (?)", ("a",)).lastrowid
    b = c.execute("INSERT INTO T (name) VALUES (?)", ("b",)).lastrowid
    assert (a, b) == (1, 2)


def test_lastrowid_ignores_rows_inserted_by_triggers(c):
    c.execute_raw("""
        CREATE FUNCTION bump() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN INSERT INTO T (name) VALUES ('from-trigger'); RETURN NULL; END $$;
        CREATE TABLE Src (id INTEGER GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY, v INTEGER);
        CREATE TRIGGER trg AFTER INSERT ON Src FOR EACH ROW EXECUTE FUNCTION bump();
    """)
    for _ in range(3):
        c.execute("INSERT INTO T (name) VALUES ('x')")
    got = c.execute("INSERT INTO Src (v) VALUES (1)").lastrowid
    assert got == 1                                          # Src's own id; lastval() would have said the trigger's T id
    assert c.execute("SELECT COUNT(*) FROM T WHERE name = 'from-trigger'").fetchone()[0] == 1


def test_lastrowid_for_composite_keys_is_none_and_the_insert_still_works(c):
    cur = c.execute("INSERT INTO P VALUES (1, 2)")
    assert cur.lastrowid is None and cur.rowcount == 1


def test_explicit_ids_are_returned_as_given(c):
    assert c.execute("INSERT INTO T (id, name) VALUES (?, ?)", (50, "a")).lastrowid == 50


def test_insert_or_ignore_reports_nothing_on_conflict_and_does_not_abort(c):
    c.execute("INSERT OR IGNORE INTO U VALUES ('a', 1)")
    cur = c.execute("INSERT OR IGNORE INTO U VALUES ('a', 2)")
    assert cur.rowcount == 0
    assert c.execute("SELECT v FROM U").fetchone()[0] == 1
    c.commit()


def test_executemany_and_rowcount(c):
    cur = c.executemany("INSERT INTO U VALUES (?, ?)", [("a", 1), ("b", 2), ("c", 3)])
    assert c.execute("SELECT COUNT(*) FROM U").fetchone()[0] == 3
    assert c.execute("UPDATE U SET v = v + 1 WHERE v > 1").rowcount == 2


def test_sequences_resume_after_explicit_id_inserts(c):
    c.execute("INSERT INTO T (id, name) VALUES (10, 'a')")
    c.commit()
    pgschema.sync_sequences(c)
    assert c.execute("INSERT INTO T (name) VALUES ('b')").lastrowid == 11


# ------------------------------------------------------------------------------------------------------ pragmas
def test_pragma_table_info_lists_columns(c):
    cols = [r["name"] for r in c.execute("PRAGMA table_info(T)").fetchall()]
    assert cols == ["id", "name", "n", "x", "flag"]
    assert c.execute("PRAGMA table_info(nope)").fetchall() == []


def test_other_pragmas_are_harmless_no_ops(c):
    assert c.execute("PRAGMA foreign_keys = ON").fetchall() == []
    assert c.execute("PRAGMA journal_mode = WAL").fetchone() is None


def test_table_exists_and_database_id(c, url):
    assert dialect.table_exists(c, "t") and dialect.table_exists(c, "T") and not dialect.table_exists(c, "nope")
    assert dialect.database_id(c) == dialect.redact(c.target)


def test_query_df(c):
    pd = pytest.importorskip("pandas")
    c.executemany("INSERT INTO T (name, n) VALUES (?, ?)", [("a", 1), ("b", 2)])
    df = dialect.query_df(c, "SELECT name, n FROM T WHERE n >= ? ORDER BY n", (1,))
    assert list(df.columns) == ["name", "n"] and df.n.tolist() == [1, 2]
    assert dialect.query_df(c, "SELECT name FROM T WHERE n > 99").empty


# --------------------------------------------------------------------------------------------------------- pool
def test_connections_are_pooled_and_reused(url):
    a = dialect.connect(url)
    inner = a._c
    a.close()
    b = dialect.connect(url)
    assert b._c is inner
    b.close()
    b.close()                                                # closing twice is harmless


def test_pool_exhaustion_raises_busy(url, monkeypatch):
    monkeypatch.setattr(pg, "POOL_MAX", 1)
    pg.forget(url)
    a = dialect.connect(url)
    pool = pg._pool_for(url)
    t0 = time.monotonic()
    with pytest.raises(pg.Busy):
        pool.acquire(timeout=0.2)
    assert time.monotonic() - t0 < 2
    a.close()
    pg.forget(url)


def test_a_dead_idle_connection_is_replaced_not_handed_out(url, monkeypatch):
    a = dialect.connect(url)
    a.execute("SELECT 1")
    a.close()
    pool = pg._pool_for(url)
    conn, _ = pool.idle[-1]
    pool.idle[-1] = (conn, time.monotonic() - 3600)          # looks long idle -> will be pinged
    conn.close()                                             # ...and the server side is gone
    b = dialect.connect(url)
    assert b.execute("SELECT 1").fetchone()[0] == 1
    b.close()


def test_pools_are_per_process(url):
    key = (os.getpid(), url)
    dialect.connect(url).close()
    assert key in pg._POOLS and not any(k[0] != os.getpid() and k[1] == url for k in pg._POOLS)


# ------------------------------------------------------------------------------------------------ schema loading
def test_order_statements_puts_parents_first_and_inserts_after_their_parents():
    stmts = ["INSERT INTO Child VALUES (1, 1)", "CREATE TABLE Child (id INTEGER, p INTEGER REFERENCES Parent(id))",
             "-- note\nCREATE TABLE Parent (id INTEGER PRIMARY KEY)", "INSERT INTO Parent VALUES (1)", "CREATE INDEX i ON Child (p)"]
    out = [s.split("(")[0].strip().split("\n")[-1] for s in pgschema.order_statements(stmts)]
    assert out == ["CREATE TABLE Parent", "CREATE TABLE Child", "INSERT INTO Parent VALUES", "INSERT INTO Child VALUES", "CREATE INDEX i ON Child"]


def test_circular_references_are_reported():
    with pytest.raises(ValueError, match="circular"):
        pgschema.order_statements(["CREATE TABLE A (x INTEGER REFERENCES B(x))", "CREATE TABLE B (x INTEGER REFERENCES A(x))"])


def test_load_script_runs_sqlite_flavoured_text(c):
    pgschema.load_script(c, 'INSERT INTO "Kid" VALUES (1, 1);\nCREATE TABLE "Kid" (id INTEGER PRIMARY KEY AUTOINCREMENT, pid INTEGER REFERENCES Par(id));\n'
                            "CREATE TABLE Par (id INTEGER PRIMARY KEY); INSERT INTO Par VALUES (1);")
    assert c.execute("SELECT COUNT(*) FROM Kid").fetchone()[0] == 1


def test_fingerprint_changes_with_any_input():
    assert pgschema.fingerprint("a", "b") == pgschema.fingerprint("a", "b")
    assert pgschema.fingerprint("a", "b") != pgschema.fingerprint("a", "c")


def test_redact_hides_the_password():
    assert dialect.redact("postgresql://u:secret@h:5432/db?sslmode=require") == "postgresql://u:***@h:5432/db?sslmode=require"
    assert dialect.redact("postgresql://u@h/db") == "postgresql://u@h/db"
    assert dialect.redact("cc.db") == "cc.db"
    assert dialect.normalize("postgres://u@h/db") == "postgresql://u@h/db"


def test_glob_matches_exactly_what_sqlite_matches(c):
    import sqlite3
    s = sqlite3.connect(":memory:")
    pats = ["a[bc]d", "a[^bc]d", "a[!bc]d", "a[]x]", "a[b", "*.py", "a?c", "[a-c]*", "x.y", "[^a-c]", "a*b*c", "a[\\b]", "a[[]", "a[[:alpha:]]", "a%", "a_c"]
    texts = ["abd", "aed", "a]", "ax", "a[b", "m.py", "mpy", "abc", "xzy", "x.y", "d", "b", "aXbYc", "ac", "a\\", "a[", "a:", "a!", "a]d", "a%", "a_c", "a\nb"]
    for p in pats:
        for t in texts:
            sql = "SELECT ? GLOB '%s'" % p.replace("'", "''")             # the pattern must be a literal for the translator
            want = bool(s.execute(sql, (t,)).fetchone()[0])
            got = bool(c.execute(sql, (t,)).fetchone()[0])
            assert got == want, (p, t, want)
    c.rollback()


def test_strftime_with_literal_text_runs_on_postgres(c):
    assert c.execute("SELECT strftime('%Y week %m', '2026-11-25 10:00:00')").fetchone()[0] == "2026 week 11"
    assert c.execute("SELECT strftime('%d/%m/%Y %H:%M', '2026-01-02 03:04:05')").fetchone()[0] == "02/01/2026 03:04"
    c.rollback()


# ------------------------------------------------------------------------------------------------ added after mutation testing
def test_numeric_loader_special_values_and_shapes(c):
    r = c.execute("SELECT 'NaN'::numeric, 'Infinity'::numeric, '-Infinity'::numeric, 5::numeric, 5.5::numeric, 1e3::numeric").fetchone()
    assert r[0] != r[0] and r[1] == float("inf") and r[2] == float("-inf")
    assert r[3] == 5 and type(r[3]) is int and r[4] == 5.5 and type(r[4]) is float and type(r[5]) is int and r[5] == 1000
    assert type(c.execute("SELECT SUM(n) FROM T").fetchone()[0]) is type(None)


def test_parameters_are_normalised(c):
    import numpy as np
    c.execute("INSERT INTO T (name, n, x, flag) VALUES (?, ?, ?, ?)", ("a\x00b", np.int64(7), np.float32(1.5), np.bool_(True)))
    r = c.execute("SELECT name, n, x, flag FROM T").fetchone()
    assert tuple(r) == ("ab", 7, 1.5, 1)
    c.rollback()
    assert pg._norm_params(("x", None, 3, 2.5, True)) == ("x", None, 3, 2.5, 1)


def test_the_cursor_api_follows_sqlite3(c):
    c.executemany("INSERT INTO T (name, n) VALUES (?, ?)", [("a", 1), ("b", 2), ("c", 3)])
    cur = c.cursor()
    assert isinstance(cur, pg.Cursor) and cur.description is None and cur.rowcount == -1
    assert cur.fetchone() is None and cur.fetchall() == [] and cur.fetchmany() == [] and list(cur) == []
    assert cur.execute("SELECT name FROM T ORDER BY id") is cur
    assert [d[0] for d in cur.description] == ["name"]
    assert cur.fetchone()[0] == "a"
    assert [r[0] for r in cur.fetchmany()] == ["b"]                       # arraysize 1
    assert [r[0] for r in cur.fetchmany(5)] == ["c"]
    assert cur.fetchone() is None
    assert [r[0] for r in c.execute("SELECT name FROM T ORDER BY id")] == ["a", "b", "c"]
    cur2 = c.execute("SELECT name FROM T ORDER BY id")
    assert [r[0] for r in cur2.fetchmany(2)] == ["a", "b"] and [r[0] for r in cur2.fetchall()] == ["c"]
    assert c.execute("UPDATE T SET n = n + 1").rowcount == 3
    ex = c.cursor()
    assert ex.executemany("INSERT INTO T (name) VALUES (?)", [("z",), ("y",)]) is ex and ex.rowcount == 2
    ex.close()
    c.cursor().close()
    c.rollback()


def test_statements_without_result_sets_have_empty_cursors(c):
    for sql in ("INSERT INTO U VALUES ('a', 1)", "UPDATE U SET v = 2", "DELETE FROM U", "CREATE TABLE Z (a INTEGER)"):
        cur = c.execute(sql)
        assert cur.fetchone() is None and cur.fetchall() == [] and cur.fetchmany(3) == []
    for sql in ("BEGIN", "COMMIT", "ROLLBACK", "END", "PRAGMA foreign_keys = ON", "PRAGMA journal_mode"):
        cur = c.execute(sql)
        assert isinstance(cur, pg.Cursor) and cur.fetchone() is None and cur.fetchall() == []
    assert isinstance(c.executescript("CREATE TABLE Z2 (a INTEGER)"), pg.Cursor)
    assert isinstance(c.execute_raw("SELECT 1"), pg.Cursor) and c.execute_raw("SELECT 7").fetchone()[0] == 7


def test_pragma_table_info_rows_are_consumed_in_order(c):
    cur = c.execute("PRAGMA table_info(T)")
    assert cur.fetchone()["name"] == "id"
    assert [r["name"] for r in cur.fetchmany(2)] == ["name", "n"]
    assert [r["name"] for r in cur.fetchall()] == ["x", "flag"]
    assert cur.fetchone() is None and cur.fetchmany(3) == []
    assert [r["name"] for r in c.execute("PRAGMA table_info(T)")] == ["id", "name", "n", "x", "flag"]
    assert [r["cid"] for r in c.execute("PRAGMA table_info(t)")] == [0, 1, 2, 3, 4]               # case-insensitive table name


def test_dml_opens_a_transaction_once_and_selects_do_not(c):
    seen = []
    real = c._c.execute

    def spy(q, *a, **k):
        seen.append(q if isinstance(q, str) else str(q))
        return real(q, *a, **k)
    c._c.execute = spy
    try:
        c.execute("SELECT 1")
        assert not c.in_transaction and seen.count("BEGIN") == 0
        c.execute("INSERT INTO U VALUES ('a', 1)")
        c.execute("UPDATE U SET v = 2")
        c.executemany("INSERT INTO U VALUES (?, ?)", [("b", 1)])
        assert c.in_transaction and seen.count("BEGIN") == 1
        c.commit()
        c.executemany("INSERT INTO U VALUES (?, ?)", [("c", 1)])
        assert seen.count("BEGIN") == 2
    finally:
        c._c.execute = real
    c.rollback()


def test_executescript_keeps_percent_signs_and_commits_what_was_pending(c):
    c.execute("INSERT INTO U VALUES ('pending', 1)")
    c.executescript("INSERT INTO U VALUES ('p', 100); INSERT INTO U VALUES ('q%r', 2)")
    assert [r[0] for r in c.execute("SELECT k FROM U ORDER BY k")] == ["p", "pending", "q%r"]
    c.rollback()
    assert c.execute("SELECT COUNT(*) FROM U").fetchone()[0] == 3                  # nothing left uncommitted: all of it was committed


def test_context_manager_returns_itself_commits_on_success_and_propagates_errors(c, url):
    with c as same:
        assert same is c
        c.execute("INSERT INTO U VALUES ('ok', 1)")
    other = dialect.connect(url)
    assert other.execute("SELECT COUNT(*) FROM U").fetchone()[0] == 1
    with pytest.raises(ValueError):
        with c:
            c.execute("INSERT INTO U VALUES ('lost', 1)")
            raise ValueError("boom")
    assert other.execute("SELECT COUNT(*) FROM U").fetchone()[0] == 1
    other.close()


def test_close_twice_releases_once_and_a_dead_connection_is_not_pooled(url):
    a = dialect.connect(url)
    pool = pg._pool_for(url)
    total = pool.total
    a.close()
    a.close()
    assert pool.total == total and len(pool.idle) == 1
    b = dialect.connect(url)
    b._c.close()                                              # the socket died under the caller
    n_idle = len(pool.idle)
    b.close()
    assert len(pool.idle) == n_idle and pool.total == total - 1
    pg.forget(url)


def test_release_rolls_back_leftovers_and_discards_a_connection_that_cannot(url):
    a = dialect.connect(url)
    a.execute("CREATE TABLE Z (a INTEGER)")
    a.execute("INSERT INTO Z VALUES (1)")
    inner, pool = a._c, pg._pool_for(url)
    a.close()
    assert pool.idle[-1][0] is inner and inner.info.transaction_status == pg.psycopg.pq.TransactionStatus.IDLE
    b = dialect.connect(url)
    assert b.execute("SELECT COUNT(*) FROM Z").fetchone()[0] == 0                     # the insert was rolled back
    b.execute("INSERT INTO Z VALUES (2)")
    before_total = pool.total

    def broken(*_a, **_k):
        raise RuntimeError("socket gone")
    b._c.execute = broken
    b.close()
    assert pool.total == before_total - 1 and all(x[0] is not b._c for x in pool.idle)
    pg.forget(url)


def test_idle_ping_only_for_connections_idle_longer_than_the_limit(url, monkeypatch):
    pool = pg._pool_for(url)
    a = dialect.connect(url)
    a.execute("SELECT 1")
    inner = a._c
    a.close()
    calls = []
    real = inner.execute
    inner.execute = lambda q, *x, **k: (calls.append(q), real(q, *x, **k))[1]
    monkeypatch.setattr(pg, "IDLE_PING_S", 1000.0)
    b = dialect.connect(url)
    assert b._c is inner and calls == []                                   # fresh enough: handed out without a ping
    b.close()
    pool.idle[-1] = (pool.idle[-1][0], time.monotonic() - 2000)
    c2 = dialect.connect(url)
    assert c2._c is inner and calls == ["SELECT 1"]                         # old enough: pinged
    c2.close()
    inner.execute = real
    pg.forget(url)


def test_close_pools_closes_only_this_process_pools(url):
    mine = dialect.connect(url)
    inner = mine._c
    mine.close()
    closed = []

    class Foreign:
        def close_all(self):
            closed.append("foreign")
    pg._POOLS[(os.getpid() + 1, "foreign-dsn")] = Foreign()
    try:
        pg.close_pools()
    finally:
        del pg._POOLS[(os.getpid() + 1, "foreign-dsn")]
    assert closed == [] and inner.closed


def test_lock_timeout_defaults_and_waiting_time(c, url):
    assert dialect.connect(url).lock_timeout == 10
    assert pg.Connection(url).lock_timeout == pg.LOCK_TIMEOUT_S
    assert pg.Connection(url, 0).lock_timeout == 0.0 and pg.Connection(url, 2.5).lock_timeout == 2.5
    holder = dialect.connect(url)
    holder.begin_write("w")
    waiter = pg.Connection(url, 0.4)
    t0 = time.monotonic()
    with pytest.raises(pg.Busy):
        waiter.begin_write("w")
    waited = time.monotonic() - t0
    assert 0.3 <= waited < 3
    assert not waiter.in_transaction                                         # the failed attempt left nothing open
    zero = pg.Connection(url, 0)
    t0 = time.monotonic()
    with pytest.raises(pg.Busy):
        zero.begin_write("w")
    assert time.monotonic() - t0 < 1
    holder.rollback()
    waiter.begin_write()                                                     # the default lock name works
    waiter.rollback()
    for x in (holder, waiter, zero):
        x.close()


def test_row_classes_are_cached_per_column_names(c):
    a = c.execute("SELECT 1 AS q, 2 AS w").fetchone()
    b = c.execute("SELECT 3 AS q, 4 AS w").fetchone()
    assert type(a) is type(b) and a.keys() == ["q", "w"]
