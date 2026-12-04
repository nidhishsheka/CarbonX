"""The Merkle tree over the trade ledger's own blocks (RFC 6962, the same construction the audit reports use).

Leaf i is SHA-256(0x00 || "block_id|hash|payload") for the i-th block in block_id order; the root over blocks 1..N
is what the contract stores. Because it is a prefix tree, the root at head N is the same value whether it is
computed now or computed later - which is what makes "the database still agrees with the chain" checkable.
"""
from ..platform import audit

__all__ = ["Snapshot", "snapshot", "prefix_roots", "proof", "check_proof"]


class Snapshot(dict):
    """{"root", "head_block", "head_hash", "record_count"} for the ledger prefix up to and including head_block."""


def _rows(conn, upto=None):
    sql, args = "SELECT block_id, hash, payload FROM Trade_Block", []
    if upto is not None:
        sql, args = sql + " WHERE block_id <= ?", [upto]
    return conn.execute(sql + " ORDER BY block_id", args).fetchall()


def _leaves(rows):
    return [audit.leaf_hash(audit.record_bytes(r["block_id"], r["hash"], r["payload"])) for r in rows]


def snapshot(conn, upto=None):
    """Root over blocks 1..upto (default: everything). None for an empty ledger or when `upto` is below the first block."""
    rows = _rows(conn, upto)
    if not rows:
        return None
    last = rows[-1]
    return Snapshot(root=audit.merkle_root(_leaves(rows)).hex(), head_block=last["block_id"], head_hash=last["hash"], record_count=len(rows))


def prefix_roots(conn, heads):
    """{head_block: root_hex or None} for several heads with one pass over the ledger."""
    rows = _rows(conn, max(heads) if heads else None)
    leaves = _leaves(rows)
    ids = [r["block_id"] for r in rows]
    out = {}
    for h in heads:
        n = sum(1 for i in ids if i <= h)
        out[h] = audit.merkle_root(leaves[:n]).hex() if n else None
    return out


def proof(conn, block_id, head_block):
    """Inclusion proof of ledger block `block_id` in the tree over blocks 1..head_block, or None if it is not in that prefix."""
    rows = _rows(conn, head_block)
    idx = next((i for i, r in enumerate(rows) if r["block_id"] == block_id), None)
    if idx is None:
        return None
    r = rows[idx]
    record = audit.record_bytes(r["block_id"], r["hash"], r["payload"])
    leaves = _leaves(rows)
    return {"block_id": block_id, "index": idx, "tree_size": len(rows), "record": record.decode("utf-8"),
            "path": [[side, h] for side, h in audit.inclusion_path(leaves, idx)], "root": audit.merkle_root(leaves).hex(),
            "head_block": rows[-1]["block_id"], "head_hash": rows[-1]["hash"]}


def check_proof(record, path, root_hex):
    """Offline: does `record` (str or bytes) lie under `root_hex` via `path`? Needs nothing but the arguments."""
    rec = record.encode("utf-8") if isinstance(record, str) else bytes(record)
    try:
        return audit.verify_inclusion(rec, [(s, h) for s, h in path], root_hex)
    except (ValueError, TypeError):
        return False
