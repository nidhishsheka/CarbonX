"""A PostgreSQL connection that behaves like the `sqlite3` connection the rest of CarbonX was written against.

The goal is not to hide PostgreSQL; it is to keep ~400 existing statements and their tests meaningful on both engines.
Everything that is *different* between the engines is decided here, in one file, and written down:

  transactions   sqlite3 opens a transaction implicitly before the first INSERT/UPDATE/DELETE and `commit()` ends it.
                 The driver here runs in autocommit and does exactly that (BEGIN before the first DML when idle), so
                 `if conn.in_transaction: conn.commit()` means the same on both.
  BEGIN IMMEDIATE  SQLite's whole-database write lock has no PostgreSQL twin. The code names the thing it is
                 serialising instead (`conn.begin_write("ledger")`): PostgreSQL takes a transaction-scoped advisory
                 lock on that name; SQLite still does BEGIN IMMEDIATE. A raw "BEGIN IMMEDIATE" is refused so that a
                 forgotten call site fails loudly instead of silently losing its serialisation.
  failed statements  PostgreSQL aborts the whole transaction after an error (SQLite only undoes the statement). Callers
                 that catch an IntegrityError must roll back before reusing the connection.
  types          NUMERIC comes back as int (no decimal point) or float, booleans as 0/1, rows support row[0], row["x"]
                 (case-insensitive) and dict(row) like sqlite3.Row. Timestamps are TEXT in this schema (see translate.py).
  lastrowid      INSERT ... RETURNING <the single-column primary key>, so a row inserted by a trigger cannot be
                 mistaken for the caller's (lastval() would be).
  pooling        opening a TLS connection per web request costs more than the request. Connections are pooled per
                 (process, DSN); `close()` returns the connection after rolling back anything left open. The pool is
                 keyed by PID because a forked gunicorn worker must never reuse its parent's socket.
"""
import os
import re
import threading
import time

import psycopg
from psycopg import errors as pgerrors
from psycopg.adapt import Loader

from .pgschema import lock_key
from .translate import PARAM, TranslateError, split_statements, translate

IntegrityError = psycopg.IntegrityError
OperationalError = psycopg.OperationalError
LOCK_TIMEOUT_S = float(os.environ.get("CARBONX_PG_LOCK_TIMEOUT", "10"))
POOL_MAX = int(os.environ.get("CARBONX_PG_POOL", "10"))
IDLE_PING_S = 30.0                       # a connection idle longer than this is pinged before reuse (cloud proxies drop idle sockets)


class Busy(OperationalError):
    """A write lock could not be obtained in time (SQLite: 'database is locked')."""


# ------------------------------------------------------------------------------------------------ rows and types
class Row(tuple):
    """tuple + name access, like sqlite3.Row. A subclass per result shape carries the column names."""
    _names = ()
    _index = {}

    def __getitem__(self, key):
        if isinstance(key, str):
            try:
                return tuple.__getitem__(self, self._index[key.lower()])
            except KeyError:
                raise IndexError("No item with that key") from None
        return tuple.__getitem__(self, key)

    def keys(self):
        return list(self._names)


_ROW_CLASSES = {}


def _row_class(names):
    cls = _ROW_CLASSES.get(names)
    if cls is None:
        index = {}
        for i, n in enumerate(names):
            index.setdefault(n.lower(), i)
        cls = type("Row", (Row,), {"_names": names, "_index": index, "__slots__": ()})
        if len(_ROW_CLASSES) < 2048:
            _ROW_CLASSES[names] = cls
    return cls


def _row_factory(cursor):
    desc = cursor.description
    if desc is None:
        return tuple
    cls = _row_class(tuple(c.name for c in desc))
    return lambda values: tuple.__new__(cls, values)


class _NumericLoader(Loader):
    """SQLite is dynamically typed: SUM of integers is an integer, ROUND(x, 2) a float. NUMERIC text with no decimal
    point becomes int, anything else float, so downstream arithmetic and JSON look the same on both engines."""

    def load(self, data):
        s = bytes(data).decode("ascii")
        if s in ("NaN", "Infinity", "-Infinity"):
            return float(s)
        if "." in s or "e" in s or "E" in s:
            return float(s)
        return int(s)


class _BoolLoader(Loader):
    def load(self, data):
        return 1 if bytes(data) == b"t" else 0


def _norm_params(params):
    out = []
    for p in params:
        if isinstance(p, bool):
            out.append(int(p))
        elif isinstance(p, str) and "\x00" in p:
            out.append(p.replace("\x00", ""))                 # PostgreSQL text cannot hold NUL (SQLite can); it is never meaningful
        elif type(p).__module__ == "numpy" and hasattr(p, "item"):
            v = p.item()
            out.append(int(v) if isinstance(v, bool) else v)
        else:
            out.append(p)
    return tuple(out)


# -------------------------------------------------------------------------------------------------------- the pool
class _Pool:
    def __init__(self, dsn):
        self.dsn = dsn
        self.idle = []                      # [(connection, returned_at)]
        self.total = 0
        self.cv = threading.Condition()

    def _new(self):
        c = psycopg.connect(self.dsn, autocommit=True, row_factory=_row_factory, prepare_threshold=None,
                            connect_timeout=int(os.environ.get("CARBONX_PG_CONNECT_TIMEOUT", "10")),
                            application_name=os.environ.get("CARBONX_PG_APP_NAME", "carbonx"))
        c.adapters.register_loader("numeric", _NumericLoader)
        c.adapters.register_loader("bool", _BoolLoader)
        return c

    def acquire(self, timeout=30.0):
        deadline = time.monotonic() + timeout
        with self.cv:
            while True:
                while self.idle:
                    conn, since = self.idle.pop()
                    if conn.closed:
                        self.total -= 1
                        continue
                    if time.monotonic() - since > IDLE_PING_S:
                        try:
                            conn.execute("SELECT 1")
                        except Exception:                                # noqa: BLE001 - dead socket: drop it
                            self.total -= 1
                            try:
                                conn.close()
                            except Exception:                            # noqa: BLE001
                                pass
                            continue
                    return conn
                if self.total < POOL_MAX:
                    self.total += 1
                    break
                left = deadline - time.monotonic()
                if left <= 0:
                    raise Busy("connection pool exhausted (CARBONX_PG_POOL=%d)" % POOL_MAX)
                self.cv.wait(left)
        try:
            return self._new()
        except BaseException:
            with self.cv:
                self.total -= 1
                self.cv.notify()
            raise

    def release(self, conn):
        ok = not conn.closed
        if ok and conn.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
            try:
                conn.execute("ROLLBACK")                                 # whatever the caller left open is abandoned
            except Exception:                                            # noqa: BLE001
                ok = False
        with self.cv:
            if ok and not conn.closed:
                self.idle.append((conn, time.monotonic()))
            else:
                self.total -= 1
                try:
                    conn.close()
                except Exception:                                        # noqa: BLE001
                    pass
            self.cv.notify()

    def close_all(self):
        with self.cv:
            for conn, _ in self.idle:
                try:
                    conn.close()
                except Exception:                                        # noqa: BLE001
                    pass
            self.total -= len(self.idle)
            self.idle = []


_POOLS = {}
_POOL_LOCK = threading.Lock()


def _pool_for(dsn):
    key = (os.getpid(), dsn)
    with _POOL_LOCK:
        pool = _POOLS.get(key)
        if pool is None:
            pool = _POOLS[key] = _Pool(dsn)           # entries of other PIDs are left alone on purpose: closing a
        return pool                                   # socket inherited across fork() would terminate the parent's session


def forget(dsn):
    """Close and discard this process's pool for one DSN (before dropping that database, or in tests)."""
    with _POOL_LOCK:
        pool = _POOLS.pop((os.getpid(), dsn), None)
    if pool is not None:
        pool.close_all()


def close_pools():
    """Close this process's idle pooled connections (tests; clean shutdown)."""
    with _POOL_LOCK:
        pools = [p for (pid, _), p in _POOLS.items() if pid == os.getpid()]
    for p in pools:
        p.close_all()


_PK_CACHE = {}
_DML = ("INSERT", "UPDATE", "DELETE")
_PRAGMA = re.compile(r"^\s*PRAGMA\s+(\w+)\s*(?:\(\s*(\w+)\s*\)|=\s*(\w+))?", re.I)


# --------------------------------------------------------------------------------------------------------- cursors
class Cursor:
    def __init__(self, conn, inner=None, lastrowid=None, rows=None):
        self.connection = conn
        self._cur = inner
        self.lastrowid = lastrowid
        self._rows = rows
        self.arraysize = 1

    @property
    def description(self):
        return None if self._cur is None else self._cur.description

    @property
    def rowcount(self):
        return -1 if self._cur is None else self._cur.rowcount

    def _has_rows(self):
        return self._rows is not None or (self._cur is not None and self._cur.description is not None)

    def fetchone(self):
        if self._rows is not None:
            return self._rows.pop(0) if self._rows else None
        return self._cur.fetchone() if self._has_rows() else None

    def fetchall(self):
        if self._rows is not None:
            rows, self._rows = self._rows, []
            return rows
        return self._cur.fetchall() if self._has_rows() else []

    def fetchmany(self, size=None):
        size = size or self.arraysize
        if self._rows is not None:
            rows, self._rows = self._rows[:size], self._rows[size:]
            return rows
        return self._cur.fetchmany(size) if self._has_rows() else []

    def __iter__(self):
        while True:
            r = self.fetchone()
            if r is None:
                return
            yield r

    def execute(self, sql, params=None):
        c = self.connection._execute(sql, params)
        self.__dict__.update(_cur=c._cur, lastrowid=c.lastrowid, _rows=c._rows)
        return self

    def executemany(self, sql, seq):
        c = self.connection.executemany(sql, seq)
        self._cur = c._cur
        return self

    def close(self):
        if self._cur is not None:
            self._cur.close()


class Connection:
    dialect = "postgres"

    def __init__(self, dsn, timeout=None):
        self.target = dsn
        self.lock_timeout = LOCK_TIMEOUT_S if timeout is None else float(timeout)      # like sqlite3's `timeout`: how long a writer waits
        self._pool = _pool_for(dsn)
        self._c = self._pool.acquire()
        self._closed = False

    # sqlite3-compatible bits -------------------------------------------------------------------------------------
    row_factory = None                       # accepted and ignored: rows are always name-addressable

    @property
    def in_transaction(self):
        return self._c.info.transaction_status != psycopg.pq.TransactionStatus.IDLE

    def commit(self):
        if self.in_transaction:
            self._c.execute("COMMIT")

    def rollback(self):
        if self.in_transaction:
            self._c.execute("ROLLBACK")

    def close(self):
        if not self._closed:
            self._closed = True
            self._pool.release(self._c)

    def cursor(self):
        return Cursor(self)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.commit()
        else:
            self.rollback()
        return False

    # transactions ------------------------------------------------------------------------------------------------
    def begin_write(self, lock="write"):
        """Start a transaction that serialises writers of `lock`. Returns when the lock is held; raises Busy on timeout."""
        if self.in_transaction:
            raise OperationalError("cannot start a write transaction inside another one")
        ms = max(1, int(self.lock_timeout * 1000))
        try:
            self._c.execute("BEGIN; SET LOCAL lock_timeout = %d; SELECT pg_advisory_xact_lock(%d)" % (ms, lock_key(lock)))
        except pgerrors.LockNotAvailable as e:
            self._abort()
            raise Busy("could not take the %r write lock within %ss" % (lock, self.lock_timeout)) from e
        except BaseException:
            self._abort()
            raise

    def also_lock(self, lock):
        """Take a second named write lock inside the open write transaction. Lock order everywhere: 'ledger' before 'lifecycle'."""
        if not self.in_transaction:
            raise OperationalError("also_lock needs an open write transaction")
        try:
            self._c.execute("SELECT pg_advisory_xact_lock(%d)" % lock_key(lock))
        except pgerrors.LockNotAvailable as e:
            self._abort()
            raise Busy("could not take the %r write lock within %ss" % (lock, self.lock_timeout)) from e

    def _abort(self):
        try:
            if self.in_transaction:
                self._c.execute("ROLLBACK")
        except Exception:                                                # noqa: BLE001
            pass

    # execution ---------------------------------------------------------------------------------------------------
    def execute_raw(self, sql):
        """Send PostgreSQL-native text untouched (function bodies, extensions). No parameters."""
        return Cursor(self, self._c.execute(sql))

    def _pk_of(self, table):
        key = table.lower()
        if key in _PK_CACHE:
            return _PK_CACHE[key]
        row = self._c.execute(
            "SELECT a.attname FROM pg_index i JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = ANY(i.indkey) "
            "WHERE i.indrelid = to_regclass(%s) AND i.indisprimary", (key,)).fetchall()
        if not row:
            return None                                                  # table may not exist yet: ask again next time
        pk = row[0][0] if len(row) == 1 else None
        _PK_CACHE[key] = pk
        return pk

    def _finalize(self, text, with_params):
        if with_params:
            return text.replace("%", "%%").replace(PARAM, "%s")
        return text

    def _pragma(self, sql):
        m = _PRAGMA.match(sql)
        name = (m.group(1) if m else "").lower()
        if name == "table_info":
            rows = self._c.execute(
                "SELECT ordinal_position - 1 AS cid, column_name AS name, data_type AS type, "
                "CASE is_nullable WHEN 'NO' THEN 1 ELSE 0 END AS \"notnull\", column_default AS dflt_value, 0 AS pk "
                "FROM information_schema.columns WHERE table_schema = current_schema() AND lower(table_name) = lower(%s) "
                "ORDER BY ordinal_position", (m.group(2),)).fetchall()
            return Cursor(self, None, rows=list(rows))
        return Cursor(self, None, rows=[])                               # foreign_keys / journal_mode / ...: meaningless here

    def _execute(self, sql, params=None):
        head = sql.lstrip()[:16].upper()
        if head.startswith("PRAGMA"):
            return self._pragma(sql)
        tr = translate(sql)
        if tr.first == "BEGIN":
            if "IMMEDIATE" in sql.upper():
                raise OperationalError("BEGIN IMMEDIATE is SQLite-only: use conn.begin_write('<lock name>')")
            if not self.in_transaction:
                self._c.execute("BEGIN")
            return Cursor(self)
        if tr.first in ("COMMIT", "END"):
            self.commit()
            return Cursor(self)
        if tr.first == "ROLLBACK":
            self.rollback()
            return Cursor(self)

        text, pk = tr.sql, None
        if tr.insert_table:
            pk = self._pk_of(tr.insert_table)
            if pk:
                text += " RETURNING " + pk
        if tr.first in _DML and not self.in_transaction:
            self._c.execute("BEGIN")
        args = None if params is None else _norm_params(params)
        final = self._finalize(text, args is not None)
        try:
            cur = self._c.execute(final, args)
        except pgerrors.LockNotAvailable as e:
            raise Busy(str(e)) from e
        if pk:
            rows = cur.fetchall()
            return Cursor(self, cur, lastrowid=rows[-1][0] if rows else None, rows=[])
        return Cursor(self, cur)

    def execute(self, sql, params=None):
        return self._execute(sql, params)

    def executemany(self, sql, seq):
        tr = translate(sql)
        if tr.first in _DML and not self.in_transaction:
            self._c.execute("BEGIN")
        final = self._finalize(tr.sql, True)
        cur = self._c.cursor()
        cur.executemany(final, [_norm_params(p) for p in seq])
        return Cursor(self, cur)

    def executescript(self, script):
        """Like sqlite3: commit what is pending, then run each statement; here inside one transaction so a failing
        script leaves nothing half-applied (SQLite's executescript is not atomic; this is stricter)."""
        self.commit()
        statements = split_statements(script)
        self._c.execute("BEGIN")
        try:
            for st in statements:
                tr = translate(st)
                if tr.first in ("BEGIN", "COMMIT", "END"):
                    continue
                self._c.execute(self._finalize(tr.sql, False))
            self._c.execute("COMMIT")
        except BaseException:
            self._abort()
            raise
        return Cursor(self)


def connect(dsn, timeout=10):
    return Connection(dsn, timeout)


__all__ = ["Busy", "Connection", "IntegrityError", "OperationalError", "Row", "TranslateError", "close_pools", "connect", "lock_key"]
