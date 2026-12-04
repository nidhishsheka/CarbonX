"""A self-contained demonstration of what anchoring buys: an attacker with full database access rewrites history,
keeps the ledger's own hash chain valid, and is still caught - because the root was pinned somewhere they cannot edit.

Runs on a COPY of the database against the simulated chain; nothing real is touched.
"""
import json
import os
import shutil
import tempfile

from ..db import connect, ensure_platform_schema
from ..services import ledger
from . import anchoring, ledgertree
from .backend import SimBackend


def drop_locks(conn):
    for t in ("trade_block_no_update", "trade_block_no_delete", "credit_tx_locked_update", "credit_tx_locked_delete"):
        conn.execute(f"DROP TRIGGER IF EXISTS {t}")


def rewrite_history(conn, from_block, amount=999.0):
    """Change block `from_block` AND the transaction it records, then recompute every later hash. The ledger's own
    verification passes afterwards; only an earlier commitment held elsewhere can show it happened."""
    drop_locks(conn)
    rows = conn.execute("SELECT block_id, payload FROM Trade_Block WHERE block_id >= ? ORDER BY block_id", (from_block,)).fetchall()
    prev = conn.execute("SELECT hash FROM Trade_Block WHERE block_id = ?", (from_block - 1,)).fetchone()
    prev = prev[0] if prev else ledger.GENESIS
    for r in rows:
        payload = r["payload"]
        if r["block_id"] == from_block:
            d = json.loads(payload)
            d["credit_amount"] = amount
            payload = json.dumps(d, sort_keys=True, separators=(",", ":"))
            conn.execute("UPDATE Credit_Transaction SET credit_amount = ? WHERE transaction_id = ?", (amount, d["transaction_id"]))
        h = ledger.block_hash(r["block_id"], prev, payload)
        conn.execute("UPDATE Trade_Block SET prev_hash = ?, payload = ?, hash = ? WHERE block_id = ?", (prev, payload, h, r["block_id"]))
        prev = h
    conn.commit()


def run_demo(db_path, out=print):
    """Anchor the ledger in thirds, rewrite a block in the middle, and show what each check says. Returns the final verdict."""
    tmp = tempfile.mkdtemp(prefix="carbonx_demo_")
    try:
        copy = os.path.join(tmp, "demo.db")
        shutil.copyfile(db_path, copy)
        conn = connect(copy)
        ensure_platform_schema(conn)
        n = conn.execute("SELECT COUNT(*) FROM Trade_Block").fetchone()[0]
        if n < 6:
            out(f"The ledger has only {n} blocks; the demo needs at least 6.")
            return None
        chain, cfg = SimBackend(), anchoring.settings({"ANCHOR_CONFIRMATIONS": 1, "ANCHOR_MIN_BLOCKS": 1})
        heads = [n // 3, 2 * n // 3, n]
        for h in heads:                                           # pin the ledger as it was at each third
            snap = ledgertree.snapshot(conn, upto=h)
            conn.execute("INSERT INTO Chain_Anchor (chain_id, contract, head_block, record_count, root, head_hash, status, created_at) VALUES (31337, '0xsimulatedcontract', ?, ?, ?, ?, 'preparing', 0)",
                         (h, snap["record_count"], snap["root"], snap["head_hash"]))
            conn.commit()
            chain.submit(snap["root"], h, snap["head_hash"], snap["record_count"])
        anchoring.reconcile(conn, chain, 1.0, cfg)
        out(f"1. Anchored the ledger at blocks {heads} on a simulated chain (3 transactions, {chain.count()} anchors, chain hash {chain.chain_hash()[:16]}...).")
        v = anchoring.verify(conn, chain)
        out(f"2. Verifying database against chain: {v['verdict']}.")
        target = heads[0] + 1
        before = ledger.verify_chain(conn)
        rewrite_history(conn, target)
        after = ledger.verify_chain(conn)
        out(f"3. An attacker rewrites block {target} (and the trade it records), then recomputes every later hash.")
        out(f"   The ledger's own chain check says: ok={after['ok']} (before the attack: ok={before['ok']}). The attack is invisible to it.")
        v = anchoring.verify(conn, chain)
        out(f"4. The same verification against the chain now says: {v['verdict'].upper()}.")
        for a in v["anchors"]:
            out(f"   anchor at block {a['head_block']:>5}: {'matches' if a['ok'] else 'DIFFERS - ' + a['problems'][0]}")
        if v["tamper_window"]:
            lo, hi = v["tamper_window"]
            out(f"5. Localised: the change is in blocks {lo + 1} to {hi}. (The real edit was block {target}.)")
        conn.close()
        return v["verdict"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
