"""Independently checkable commitments over the credit lifecycle.

  credit tree   RFC 6962 Merkle tree over Credit_Event (the same construction as the trade ledger and the audit reports). A prefix
                root never changes, so a root recorded earlier can be re-checked against the database later, and any single event can be
                proven to lie under a root with a short path that needs nothing but the root.
  calc root     Merkle root over Emission_Calc as it is NOW. That table is mutable by design (figures are recalculated, approvals
                withdrawn), so this root says "the state at the moment of the checkpoint"; it cannot prove the past later, but it can be
                pinned outside the database and compared with the current state.
  combined      SHA-256 over the trade-ledger root, the credit root and the calc root: ONE value to pin externally.

`checkpoint` stores such a snapshot in an append-only table. `verify_checkpoints` re-checks every stored one: the trade and credit trees
must still reproduce the recorded prefix roots. What this does NOT do yet: write the combined value to the smart contract. The deployed
contract anchors one stream (the trade ledger), so putting this on chain needs a contract change; until then, pin `combined` somewhere
the database owner cannot edit (a git commit, an email, a notary).
"""
import hashlib

from ..chain import ledgertree
from ..platform import audit
from . import ledger

EMPTY = hashlib.sha256(b"").hexdigest()


def _event_record(r):
    payload = ledger.canonical({"type": r["event_type"], "batch": r["batch_id"], "from": r["from_est"], "to": r["to_est"], "start": r["serial_start"],
                                "end": r["serial_end"], "qty": r["quantity"], "actor": r["actor"], "ref": r["ref"], "ts": r["created_at"]})
    return audit.record_bytes(r["event_id"], r["hash"], payload)


def _events(conn, upto=None):
    q, a = "SELECT * FROM Credit_Event", ()
    if upto is not None:
        q, a = q + " WHERE event_id <= ?", (upto,)
    return conn.execute(q + " ORDER BY event_id", a).fetchall()


def credit_snapshot(conn, upto=None):
    rows = _events(conn, upto)
    root = audit.merkle_root([audit.leaf_hash(_event_record(r)) for r in rows]).hex() if rows else EMPTY
    return {"root": root, "head_event": rows[-1]["event_id"] if rows else 0, "head_hash": rows[-1]["hash"] if rows else None, "count": len(rows)}


def credit_proof(conn, event_id, upto=None):
    rows = _events(conn, upto)
    idx = next((i for i, r in enumerate(rows) if r["event_id"] == event_id), None)
    if idx is None:
        return None
    leaves = [audit.leaf_hash(_event_record(r)) for r in rows]
    return {"event_id": event_id, "index": idx, "tree_size": len(rows), "record": _event_record(rows[idx]).decode("utf-8"),
            "path": [[side, h] for side, h in audit.inclusion_path(leaves, idx)], "root": audit.merkle_root(leaves).hex(), "head_event": rows[-1]["event_id"]}


check_proof = ledgertree.check_proof                 # offline: needs only the record, the path and the root


def calc_snapshot(conn):
    rows = conn.execute("SELECT calc_id, input_hash, kg_co2e, verification_status, provenance FROM Emission_Calc ORDER BY calc_id").fetchall()
    leaves = [audit.leaf_hash(audit.record_bytes(r["calc_id"], r["input_hash"], "%r|%s|%s" % (round(float(r["kg_co2e"]), 6), r["verification_status"], r["provenance"])))
              for r in rows]
    return {"root": audit.merkle_root(leaves).hex() if rows else EMPTY, "count": len(rows)}


def _trade(conn, upto=None):
    s = ledgertree.snapshot(conn, upto)
    return {"root": s["root"], "head_block": s["head_block"]} if s else {"root": EMPTY, "head_block": 0}


def combined(trade_root, credit_root, calc_root):
    return hashlib.sha256(("cx-integrity/1|%s|%s|%s" % (trade_root, credit_root, calc_root)).encode()).hexdigest()


def current(conn):
    t, c, k = _trade(conn), credit_snapshot(conn), calc_snapshot(conn)
    return {"trade_head": t["head_block"], "trade_root": t["root"], "credit_head": c["head_event"], "credit_root": c["root"],
            "calc_count": k["count"], "calc_root": k["root"], "combined": combined(t["root"], c["root"], k["root"])}


def checkpoint(conn, actor):
    """Record the current commitments. Idempotent: an unchanged state returns the existing checkpoint instead of adding a row. Commits."""
    actor = str(actor or "").strip()
    if not actor:
        raise ValueError("an acting user is required")
    cur = current(conn)
    row = conn.execute("SELECT checkpoint_id FROM Integrity_Checkpoint WHERE combined = ?", (cur["combined"],)).fetchone()
    if row:
        return {"checkpoint_id": row[0], "new": False, **cur}
    ts = conn.execute("SELECT strftime('%Y-%m-%d %H:%M:%S', 'now')").fetchone()[0]
    cid = conn.execute("INSERT INTO Integrity_Checkpoint (created_at, created_by, trade_head, trade_root, credit_head, credit_root, calc_count, calc_root, combined) "
                       "VALUES (?,?,?,?,?,?,?,?,?)", (ts, actor, cur["trade_head"], cur["trade_root"], cur["credit_head"], cur["credit_root"], cur["calc_count"],
                                                      cur["calc_root"], cur["combined"])).lastrowid
    conn.commit()
    return {"checkpoint_id": cid, "new": True, **cur}


def verify_checkpoints(conn):
    """Every stored checkpoint must still be a prefix of today's trade ledger and credit event log."""
    bad, n = [], 0
    for c in conn.execute("SELECT * FROM Integrity_Checkpoint ORDER BY checkpoint_id").fetchall():
        n += 1
        t = _trade(conn, c["trade_head"]) if c["trade_head"] else {"root": EMPTY}
        k = credit_snapshot(conn, c["credit_head"]) if c["credit_head"] else {"root": EMPTY}
        if t["root"] != c["trade_root"]:
            bad.append(f"checkpoint {c['checkpoint_id']}: the trade ledger no longer reproduces its recorded root")
        if k["root"] != c["credit_root"]:
            bad.append(f"checkpoint {c['checkpoint_id']}: the credit event log no longer reproduces its recorded root")
        if combined(c["trade_root"], c["credit_root"], c["calc_root"]) != c["combined"]:
            bad.append(f"checkpoint {c['checkpoint_id']}: the stored combined value does not match its parts")
    return {"ok": not bad, "checkpoints": n, "problems": bad}
