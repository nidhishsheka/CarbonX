"""What gets anchored. The anchoring service pins a Merkle root over an append-only, hash-chained table; this module says which table.

    LEDGER   the trade ledger (Trade_Block): who traded how many credits at what price
    CREDITS  the credit-lifecycle events (Credit_Event): every issue, transfer and retirement of a serial range - the commitment that a
             credit exists, who held it, and that it was retired (used up) and cannot be used twice

The two are anchored on two separate contracts (the same CarbonXAnchor code, deployed twice), because the contract only accepts strictly
increasing head numbers and the two tables count independently.
"""
from ..platform import audit
from ..services import credits as credit_svc
from ..services import ledger as ledger_svc

__all__ = ["LEDGER", "CREDITS", "Tree"]


class Tree:
    def __init__(self, label, table, id_col, third_col, verify_chain, anchored_event, mismatch_event, noun):
        self.label, self.table, self.id_col, self.third_col = label, table, id_col, third_col
        self._verify, self.anchored_event, self.mismatch_event, self.noun = verify_chain, anchored_event, mismatch_event, noun

    # rows -> leaves
    def _rows(self, conn, upto=None):
        sql, args = f"SELECT {self.id_col} AS rid, hash, {self.third_col} AS extra FROM {self.table}", []
        if upto is not None:
            sql, args = sql + f" WHERE {self.id_col} <= ?", [upto]
        return conn.execute(sql + f" ORDER BY {self.id_col}", args).fetchall()

    @staticmethod
    def _leaves(rows):
        return [audit.leaf_hash(audit.record_bytes(r["rid"], r["hash"], r["extra"])) for r in rows]

    def snapshot(self, conn, upto=None):
        rows = self._rows(conn, upto)
        if not rows:
            return None
        last = rows[-1]
        return dict(root=audit.merkle_root(self._leaves(rows)).hex(), head_block=last["rid"], head_hash=last["hash"], record_count=len(rows))

    def prefix_roots(self, conn, heads):
        rows = self._rows(conn, max(heads) if heads else None)
        leaves, ids = self._leaves(rows), [r["rid"] for r in rows]
        out = {}
        for h in heads:
            n = sum(1 for i in ids if i <= h)
            out[h] = audit.merkle_root(leaves[:n]).hex() if n else None
        return out

    def head_hashes(self, conn, heads):
        if not heads:
            return {}
        return {r[self.id_col]: r["hash"] for r in conn.execute(f"SELECT {self.id_col}, hash FROM {self.table} WHERE {self.id_col} IN ({','.join('?' * len(heads))})", list(heads))}

    def count_upto(self, conn, head):
        return conn.execute(f"SELECT COUNT(*) FROM {self.table} WHERE {self.id_col} <= ?", (head,)).fetchone()[0]

    def head(self, conn):
        r = conn.execute(f"SELECT COALESCE(MAX({self.id_col}), 0), COUNT(*) FROM {self.table}").fetchone()
        return r[0], r[1]

    def verify_chain(self, conn):
        return self._verify(conn)

    def proof(self, conn, rec_id, head_block):
        rows = self._rows(conn, head_block)
        idx = next((i for i, r in enumerate(rows) if r["rid"] == rec_id), None)
        if idx is None:
            return None
        r = rows[idx]
        record = audit.record_bytes(r["rid"], r["hash"], r["extra"])
        leaves = self._leaves(rows)
        return {"block_id": rec_id, "index": idx, "tree_size": len(rows), "record": record.decode("utf-8"),
                "path": [[side, h] for side, h in audit.inclusion_path(leaves, idx)], "root": audit.merkle_root(leaves).hex(),
                "head_block": rows[-1]["rid"], "head_hash": rows[-1]["hash"]}


LEDGER = Tree("ledger", "Trade_Block", "block_id", "payload", ledger_svc.verify_chain, "ledger.anchored", "ledger.anchor_mismatch", "ledger block")
CREDITS = Tree("credit commitments", "Credit_Event", "event_id", "prev_hash", credit_svc.verify, "credits.anchored", "credits.anchor_mismatch", "credit event")
