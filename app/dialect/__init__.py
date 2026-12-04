"""One database interface, two engines.

    conn = dialect.connect("cc.db")                          # SQLite (the default; zero setup)
    conn = dialect.connect("postgresql://user:pw@host/db")   # PostgreSQL

Both return an object with the same surface the application uses: execute / executemany / executescript / commit /
rollback / close / in_transaction / rows addressable by index and by name, plus three things SQL cannot say portably:

    conn.dialect            "sqlite" | "postgres"
    conn.target             the path or URL it was opened with (used to open sibling connections)
    conn.begin_write(lock)  start a transaction that serialises writers of `lock` (see pg.py for why it takes a name)

and module-level helpers for the places SQLite and PostgreSQL disagree: IntegrityError, is_busy, table_exists, query_df.
"""
import os
import sqlite3
from urllib.parse import urlsplit, urlunsplit

try:                                                       # PostgreSQL support is optional: pip install "psycopg[binary]"
    import psycopg as _psycopg
except ImportError:                                        # pragma: no cover - exercised on machines without the driver
    _psycopg = None

IntegrityError = (sqlite3.IntegrityError,) + ((_psycopg.IntegrityError,) if _psycopg else ())
OperationalError = (sqlite3.OperationalError,) + ((_psycopg.OperationalError,) if _psycopg else ())
DatabaseError = (sqlite3.DatabaseError,) + ((_psycopg.DatabaseError,) if _psycopg else ())

_URL_PREFIXES = ("postgres://", "postgresql://")


def is_url(target):
    return isinstance(target, str) and target.startswith(_URL_PREFIXES)


def normalize(target):
    """`postgres://` (Heroku/Render style) and `postgresql://` are the same thing to libpq; keep one spelling."""
    if isinstance(target, str) and target.startswith("postgres://"):
        return "postgresql://" + target[len("postgres://"):]
    return target


def redact(target):
    """A connection string that is safe to log: the password is replaced."""
    if not is_url(target):
        return str(target)
    parts = urlsplit(target)
    if parts.password:
        host = parts.hostname or ""
        if parts.port:
            host += ":%d" % parts.port
        user = parts.username or ""
        return urlunsplit((parts.scheme, "%s:***@%s" % (user, host), parts.path, parts.query, ""))
    return target


class SqliteConnection(sqlite3.Connection):
    """sqlite3.Connection plus the three attributes of the shared interface."""
    dialect = "sqlite"
    target = None

    def begin_write(self, lock="write"):
        self.execute("BEGIN IMMEDIATE")                    # SQLite has one writer at a time; the name only matters elsewhere

    def also_lock(self, lock):
        """Take a second named write lock inside the open write transaction (a no-op here: SQLite already has the one writer).
        Always take locks in the same order: 'ledger' before 'lifecycle'."""
        if not self.in_transaction:
            raise sqlite3.OperationalError("also_lock needs an open write transaction")


def connect(target, timeout=10):
    """Open `target` (a SQLite path or a PostgreSQL URL). The caller closes the connection."""
    if is_url(target):
        if _psycopg is None:
            raise RuntimeError('PostgreSQL needs the driver:  pip install "psycopg[binary]"')
        from . import pg
        return pg.connect(normalize(target), timeout)
    conn = sqlite3.connect(target, timeout=timeout, factory=SqliteConnection)   # wait for another writer instead of failing at once
    conn.target = target
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def is_busy(exc):
    """True when `exc` means 'someone else holds the write lock' on either engine."""
    if isinstance(exc, sqlite3.OperationalError):
        return "locked" in str(exc) or "busy" in str(exc)
    if _psycopg is not None:
        from . import pg
        return isinstance(exc, pg.Busy)
    return False


def table_exists(conn, name):
    if conn.dialect == "postgres":
        return conn.execute("SELECT 1 FROM information_schema.tables WHERE table_schema = current_schema() AND lower(table_name) = lower(?)",
                            (name,)).fetchone() is not None
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)).fetchone() is not None


def query_df(conn, sql, params=()):
    """Run a query and return a pandas DataFrame. (pandas.read_sql_query only speaks sqlite3 and SQLAlchemy.)"""
    import pandas as pd
    cur = conn.execute(sql, tuple(params))
    cols = [d[0] for d in cur.description]
    return pd.DataFrame.from_records([tuple(r) for r in cur.fetchall()], columns=cols)


def database_id(conn):
    """A string that identifies WHICH database a connection points at (cache keys must not leak across databases)."""
    if conn.dialect == "postgres":
        return redact(conn.target)
    return conn.execute("PRAGMA database_list").fetchone()[2]


def read_sql_query(sql, conn, params=()):
    """Drop-in for pandas.read_sql_query(sql, conn) that works on both engines."""
    return query_df(conn, sql, params)
