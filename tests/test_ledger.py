import hashlib
from app import dialect
import json
import sqlite3
import threading

import pytest

from app import create_app
from app.db import connect
from app.services import ledger
from app.services import trading as T
from app.services.trading import TradeError
from tests.test_engine import book, wallet            # noqa: F401  (fixture reuse)


def blocks(conn):
    return conn.execute("SELECT * FROM Trade_Block ORDER BY block_id").fetchall()


def raw(path):
    """A connection that can tamper: drops the defensive triggers first (verification must not rely on them)."""
    c = dialect.connect(path)
    for t in ("trade_block_no_update", "trade_block_no_delete", "credit_tx_locked_update", "credit_tx_locked_delete"):
        c.execute(f"DROP TRIGGER IF EXISTS {t}")
    if c.dialect == "postgres":                                  # SQLite connections here have foreign keys off; an owner on PostgreSQL drops the constraint
        c.execute("ALTER TABLE Trade_Block DROP CONSTRAINT IF EXISTS trade_block_transaction_id_fkey")
        c.commit()
    return c


@pytest.fixture
def traded(book):
    """A few real trades through the engine on top of the 10 backfilled demo trades."""
    lid = T.create_listing(book.conn, book.a, 10, 5.0)["id"]
    T.buy_from_listing(book.conn, lid, book.b, 3)
    T.place_bid(book.conn, book.c, 2, 6.0)
    T.direct_trade(book.conn, book.d, book.a, 1, 4.0)
    return book


# ------------------------------------------------------------------ chain construction
def test_demo_trades_are_backfilled_and_labelled(db_path):
    conn = connect(db_path)
    bs = blocks(conn)
    assert len(bs) == conn.execute("SELECT COUNT(*) FROM Credit_Transaction").fetchone()[0] == 10
    assert all(json.loads(b["payload"])["source"] == "backfill" for b in bs)
    assert bs[0]["prev_hash"] == ledger.GENESIS
    assert ledger.verify_chain(conn)["ok"]


def test_every_engine_trade_adds_exactly_one_linked_block(traded):
    conn = traded.conn
    bs = blocks(conn)
    assert [b["block_id"] for b in bs] == list(range(1, len(bs) + 1))
    assert len(bs) == conn.execute("SELECT COUNT(*) FROM Credit_Transaction").fetchone()[0]
    for prev, cur in zip(bs, bs[1:]):
        assert cur["prev_hash"] == prev["hash"]
    assert {json.loads(b["payload"])["source"] for b in bs[10:]} == {"live"}
    assert ledger.verify_chain(conn)["ok"]


def test_hash_is_independently_reproducible(traded):
    """A third party with only (block_id, prev_hash, payload) can recompute every hash."""
    for b in blocks(traded.conn):
        expect = hashlib.sha256(f"{b['block_id']}|{b['prev_hash']}|{b['payload']}".encode()).hexdigest()
        assert b["hash"] == expect


def test_payload_is_canonical_json(traded):
    for b in blocks(traded.conn):
        assert b["payload"] == json.dumps(json.loads(b["payload"]), sort_keys=True, separators=(",", ":"))


def test_head_changes_with_every_trade(book):
    heads = [ledger.verify_chain(book.conn)["head"]]
    lid = T.create_listing(book.conn, book.a, 5, 5.0)["id"]
    for _ in range(3):
        T.buy_from_listing(book.conn, lid, book.b, 1)
        heads.append(ledger.verify_chain(book.conn)["head"])
    assert len(set(heads)) == len(heads)


def test_non_trade_operations_add_no_blocks(book):
    n = len(blocks(book.conn))
    lid = T.create_listing(book.conn, book.a, 5, 5.0)["id"]          # resting ask: no trade
    T.place_bid(book.conn, book.b, 1, 1.0)                           # resting bid: no trade
    T.cancel_listing(book.conn, lid, book.a)
    assert len(blocks(book.conn)) == n


def test_failed_trade_leaves_no_block_and_no_transaction(book, monkeypatch):
    lid = T.create_listing(book.conn, book.a, 5, 5.0)["id"]
    n_blocks = len(blocks(book.conn))
    n_tx = book.conn.execute("SELECT COUNT(*) FROM Credit_Transaction").fetchone()[0]

    def boom(*a, **k):
        raise sqlite3.OperationalError("disk I/O error")
    monkeypatch.setattr(T, "update_market_history", boom)     # fails AFTER the block was appended
    with pytest.raises(sqlite3.OperationalError):
        T.buy_from_listing(book.conn, lid, book.b, 2)
    monkeypatch.undo()

    assert len(blocks(book.conn)) == n_blocks
    assert book.conn.execute("SELECT COUNT(*) FROM Credit_Transaction").fetchone()[0] == n_tx
    assert ledger.verify_chain(book.conn)["ok"]


def test_rejected_trades_add_no_blocks(book):
    n = len(blocks(book.conn))
    lid = T.create_listing(book.conn, book.a, 5, 5.0)["id"]
    for args in [(lid, book.a, 1), (lid, book.b, 99), (999999, book.b, 1)]:
        with pytest.raises(TradeError):
            T.buy_from_listing(book.conn, *args)
    assert len(blocks(book.conn)) == n


# ------------------------------------------------------------------ tamper detection
def test_editing_a_transaction_price_is_detected(traded):
    p = traded.path
    c = raw(p); c.execute("UPDATE Credit_Transaction SET price_per_credit = 1 WHERE transaction_id = (SELECT MAX(transaction_id) FROM Credit_Transaction)"); c.commit(); c.close()
    r = ledger.verify_chain(connect(p))
    assert not r["ok"] and any("price_per_credit changed" in x for x in r["problems"])


def test_editing_the_total_or_parties_is_detected(traded):
    p = traded.path
    c = raw(p)
    c.execute("UPDATE Credit_Transaction SET total_amount = total_amount + 1, buyer_est_id = ? WHERE transaction_id = (SELECT MIN(transaction_id) FROM Credit_Transaction)", (traded.d,))
    c.commit(); c.close()
    r = ledger.verify_chain(connect(p))
    assert not r["ok"] and any("total_amount" in x and "buyer_est_id" in x for x in r["problems"])


def test_editing_a_block_payload_is_detected(traded):
    p = traded.path
    c = raw(p)
    pay = c.execute("SELECT payload FROM Trade_Block WHERE block_id = 12").fetchone()[0]
    c.execute("UPDATE Trade_Block SET payload = ? WHERE block_id = 12", (pay.replace('"v":1', '"v":2'),)); c.commit(); c.close()
    r = ledger.verify_chain(connect(p))
    assert not r["ok"] and any("block 12" in x and "altered" in x for x in r["problems"])


def test_deleting_a_block_is_detected(traded):
    p = traded.path
    c = raw(p); c.execute("DELETE FROM Trade_Block WHERE block_id = 5"); c.commit(); c.close()
    r = ledger.verify_chain(connect(p))
    assert not r["ok"]
    assert any("numbering" in x for x in r["problems"]) and any("no ledger block" in x for x in r["problems"])


def test_deleting_a_transaction_is_detected(traded):
    p = traded.path
    c = raw(p); c.execute("PRAGMA foreign_keys = OFF"); c.execute("DELETE FROM Credit_Transaction WHERE transaction_id = (SELECT MAX(transaction_id) FROM Credit_Transaction)"); c.commit(); c.close()
    r = ledger.verify_chain(connect(p))
    assert not r["ok"] and any("no longer exists" in x for x in r["problems"])


def test_rewriting_one_block_consistently_still_breaks_the_next_link(traded):
    """Attacker edits block 12 AND recomputes its own hash - but block 13 still points at the old hash."""
    p = traded.path
    c = raw(p)
    b = c.execute("SELECT block_id, prev_hash, payload FROM Trade_Block WHERE block_id = 12").fetchone()
    new_payload = b[2].replace('"v":1', '"v":2')
    c.execute("UPDATE Trade_Block SET payload = ?, hash = ? WHERE block_id = 12",
              (new_payload, ledger.block_hash(12, b[1], new_payload)))
    c.commit(); c.close()
    r = ledger.verify_chain(connect(p))
    assert not r["ok"] and any("block 13" in x and "prev_hash" in x for x in r["problems"])


def test_swapping_two_blocks_is_detected(traded):
    p = traded.path
    c = raw(p)
    c.execute("PRAGMA foreign_keys = OFF")
    c.execute("UPDATE Trade_Block SET block_id = 9999 WHERE block_id = 11")
    c.execute("UPDATE Trade_Block SET block_id = 11 WHERE block_id = 12")
    c.execute("UPDATE Trade_Block SET block_id = 12 WHERE block_id = 9999")
    c.commit(); c.close()
    assert not ledger.verify_chain(connect(p))["ok"]


def test_a_transaction_inserted_behind_the_apps_back_is_flagged_not_silently_accepted(traded, db_path):
    p = traded.path
    c = dialect.connect(p)
    c.execute("INSERT INTO Credit_Transaction (seller_est_id, buyer_est_id, credit_amount, price_per_credit, total_amount) VALUES (?,?,?,?,?)",
              (traded.a, traded.b, 1, 1, 1))
    c.commit(); c.close()
    r = ledger.verify_chain(connect(p))
    assert not r["ok"] and r["unledgered"] == 1
    create_app({"DATABASE": p, "TESTING": True})                 # a restart must NOT quietly ledger it (backfill only runs on an empty chain)
    assert ledger.verify_chain(connect(p))["unledgered"] == 1


def test_changing_created_at_is_allowed_and_not_flagged(traded):
    """The simulator back-dates trades; the ledger records its own block time in the hashed payload."""
    traded.conn.execute("UPDATE Credit_Transaction SET created_at = '2020-01-01 00:00:00'")
    traded.conn.commit()
    assert ledger.verify_chain(traded.conn)["ok"]


# ------------------------------------------------------------------ defence-in-depth triggers
def test_ledger_rows_cannot_be_updated_or_deleted_through_normal_sql(traded):
    c = traded.conn
    with pytest.raises(dialect.DatabaseError, match="append-only"):
        c.execute("UPDATE Trade_Block SET payload = 'x' WHERE block_id = 1")
    c.rollback()                                           # PostgreSQL aborts the transaction after an error
    with pytest.raises(dialect.DatabaseError, match="append-only"):
        c.execute("DELETE FROM Trade_Block WHERE block_id = 1")
    c.rollback()


def test_ledgered_transactions_are_locked(traded):
    c = traded.conn
    for sql in ("UPDATE Credit_Transaction SET price_per_credit = 1",
                "UPDATE Credit_Transaction SET credit_amount = 9",
                "DELETE FROM Credit_Transaction"):
        with pytest.raises(dialect.DatabaseError, match="Ledgered"):
            c.execute(sql)
        c.rollback()
    c.rollback()
    assert ledger.verify_chain(c)["ok"]


# ------------------------------------------------------------------ migration
def test_existing_database_without_a_ledger_is_migrated_once(db_path):
    c = dialect.connect(db_path)
    for t in ("trade_block_no_update", "trade_block_no_delete", "credit_tx_locked_update", "credit_tx_locked_delete"):
        c.execute(f"DROP TRIGGER IF EXISTS {t}")
    c.execute("DROP TABLE Trade_Block")                          # what a step-4 database looks like
    if c.dialect == "postgres":
        c.execute("DELETE FROM Schema_Meta")                     # ...and it predates the schema fingerprint, so startup migrates it
    c.commit(); c.close()

    create_app({"DATABASE": db_path, "TESTING": True})
    conn = connect(db_path)
    first = blocks(conn)
    assert len(first) == 10 and all(json.loads(b["payload"])["source"] == "backfill" for b in first)
    assert ledger.verify_chain(conn)["ok"]

    create_app({"DATABASE": db_path, "TESTING": True})           # idempotent
    assert [b["hash"] for b in blocks(connect(db_path))] == [b["hash"] for b in first]


# ------------------------------------------------------------------ concurrency
def test_concurrent_trading_produces_one_unforked_chain(book):
    """Many threads trading at once: block ids stay contiguous and the chain verifies."""
    T.create_listing(book.conn, book.a, 40, 4.0)
    lid = book.conn.execute("SELECT MAX(listing_id) FROM Credit_Listing").fetchone()[0]
    buyers = [book.b, book.c, book.d]
    errors = []

    def buy(i):
        def run():
            conn = connect(book.path)
            try:
                T.buy_from_listing(conn, lid, buyers[i % 3], 1)
            except TradeError:
                pass
            except Exception as e:      # noqa: BLE001
                errors.append(e)
            finally:
                conn.close()
        return run

    ts = [threading.Thread(target=buy(i)) for i in range(24)]
    [t.start() for t in ts]; [t.join(timeout=60) for t in ts]
    assert errors == []
    r = ledger.verify_chain(book.conn)
    assert r["ok"], r["problems"]
    assert r["blocks"] == book.conn.execute("SELECT COUNT(*) FROM Credit_Transaction").fetchone()[0] == 10 + 24


# ------------------------------------------------------------------ display helper
def test_recent_blocks_decodes_names_newest_first(traded):
    rb = ledger.recent_blocks(traded.conn, limit=3)
    assert [b["block_id"] for b in rb] == sorted((b["block_id"] for b in rb), reverse=True)
    assert rb[0]["source"] == "live" and isinstance(rb[0]["seller"], str)
