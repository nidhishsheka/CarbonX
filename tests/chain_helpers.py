"""Shared helpers for the chain tests."""
import json

from app import create_app
from app.db import connect, ensure_platform_schema
from app.services import trading


def open_db(path):
    create_app({"DATABASE": path, "TESTING": True})
    c = connect(path)
    ensure_platform_schema(c)
    return c


def parties(conn):
    rows = conn.execute("SELECT est_id FROM Credit_Wallet WHERE available_credit - reserved_credit > 1 ORDER BY est_id LIMIT 2").fetchall()
    return rows[0][0], rows[1][0]


def grow(conn, n, a=None, b=None):
    """Append n more trades (and so n ledger blocks); returns the new block ids."""
    a, b = (a, b) if a else parties(conn)
    before = conn.execute("SELECT COALESCE(MAX(block_id), 0) FROM Trade_Block").fetchone()[0]
    for i in range(n):
        s, byr = (a, b) if i % 2 == 0 else (b, a)
        trading.direct_trade(conn, s, byr, 1, 10.0 + i)          # whole tonnes
    conn.commit()
    return list(range(before + 1, before + n + 1))


from app.chain.demo import drop_locks, rewrite_history  # noqa: E402,F401


def tamper(conn, block_id, amount=999.0):
    """Rewrite one block's payload behind the application's back (what an attacker with database access would do)."""
    drop_locks(conn)
    payload = json.loads(conn.execute("SELECT payload FROM Trade_Block WHERE block_id = ?", (block_id,)).fetchone()[0])
    payload["credit_amount"] = amount
    conn.execute("UPDATE Trade_Block SET payload = ? WHERE block_id = ?", (json.dumps(payload, sort_keys=True, separators=(",", ":")), block_id))
    conn.commit()
