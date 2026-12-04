"""Anchoring service: decide when to pin the ledger, drive each anchor through its life cycle, and check the database
against the chain.

Life cycle of a row in Chain_Anchor
    preparing  -> written BEFORE the transaction is sent (crash safety)
    submitted  -> transaction sent
    confirmed  -> on chain, `confirmations` blocks deep, and equal to what we meant to write
    orphaned   -> dropped or reorganised away; the same head is anchored again
    failed     -> the contract refused it, or the chain holds something different at that head (needs a human)

Every transition is decided by asking the chain what is actually there, never by what we think we sent.
"""
from .. import dialect

from ..services import ledger
from . import ledgertree
from .sources import CREDITS, LEDGER
from .backend import ChainError, Revert

DEFAULTS = {"min_blocks": 25, "min_interval": 3600.0, "confirmations": 2, "submit_timeout": 1800.0, "prepare_timeout": 120.0, "reorg_window": 64}
IN_FLIGHT = ("preparing", "submitted")


def settings(config=None, environ=None):
    """Tunables: the config mapping (ANCHOR_MIN_BLOCKS, ...), then the environment (CARBONX_ANCHOR_MIN_BLOCKS, ...), then DEFAULTS."""
    import os
    env = os.environ if environ is None else environ
    c = {k: v for k, v in {**{k[len("CARBONX_"):]: v for k, v in env.items() if k.startswith("CARBONX_ANCHOR_")}, **(config or {})}.items()}
    out = dict(DEFAULTS)
    for key, ck in (("min_blocks", "ANCHOR_MIN_BLOCKS"), ("min_interval", "ANCHOR_MIN_INTERVAL"), ("confirmations", "ANCHOR_CONFIRMATIONS"),
                    ("submit_timeout", "ANCHOR_SUBMIT_TIMEOUT"), ("reorg_window", "ANCHOR_REORG_WINDOW")):
        if c.get(ck) not in (None, ""):
            out[key] = type(DEFAULTS[key])(c[ck])
    if out["confirmations"] < 1 or out["min_blocks"] < 1 or out["min_interval"] < 0:
        raise ValueError("confirmations and min_blocks must be at least 1, min_interval at least 0")
    return out


def backend_from_config(config=None, environ=None, which="ledger"):
    """The configured chain, or None when anchoring is switched off (CHAIN_RPC_URL / CHAIN_CONTRACT unset).
    A test or embedding app may put a ready backend object under config["CHAIN_BACKEND"]. The signing key is read
    from the environment only (CARBONX_CHAIN_PRIVATE_KEY), never from a config mapping that might get logged."""
    import os
    c, env = config or {}, environ if environ is not None else os.environ
    if which == "credits":                         # the credit-commitment anchor is a second deployment of the same contract
        if c.get("CHAIN_CREDIT_BACKEND") is not None:
            return c["CHAIN_CREDIT_BACKEND"]
        url, contract = c.get("CHAIN_RPC_URL") or env.get("CARBONX_CHAIN_RPC"), c.get("CHAIN_CREDIT_CONTRACT") or env.get("CARBONX_CHAIN_CREDIT_CONTRACT")
    else:
        if c.get("CHAIN_BACKEND") is not None:
            return c["CHAIN_BACKEND"]
        url, contract = c.get("CHAIN_RPC_URL") or env.get("CARBONX_CHAIN_RPC"), c.get("CHAIN_CONTRACT") or env.get("CARBONX_CHAIN_CONTRACT")
    if not url or not contract:
        return None
    from .backend import Web3Backend
    return Web3Backend(url, contract, private_key=env.get("CARBONX_CHAIN_PRIVATE_KEY") or None, sender=env.get("CARBONX_CHAIN_SENDER") or None)


def _key(backend):
    i = backend.info()
    return int(i["chain_id"]), str(i["contract"]).lower(), int(i["block_number"])


def _rows(conn, chain_id, contract, where="", args=()):
    return conn.execute(f"SELECT * FROM Chain_Anchor WHERE chain_id = ? AND contract = ? {where} ORDER BY head_block", (chain_id, contract, *args)).fetchall()


def _same(a, row):
    return a is not None and a.root == row["root"] and a.head_hash == row["head_hash"] and a.record_count == row["record_count"]


# ------------------------------------------------------------------------------------------------ reconcile
def reconcile(conn, backend, now, cfg=None):
    """Move every non-final row to the state the chain says it is in. Returns {"confirmed": n, "orphaned": n, "failed": n, "waiting": n}."""
    cfg = cfg or DEFAULTS
    chain_id, contract, height = _key(backend)
    out = {"confirmed": 0, "orphaned": 0, "failed": 0, "waiting": 0}
    if conn.in_transaction:
        conn.commit()
    conn.begin_write("anchor")
    try:
        live = _rows(conn, chain_id, contract, "AND (status IN ('preparing','submitted') OR (status = 'confirmed' AND chain_block >= ?))", (height - cfg["reorg_window"],))
        for r in live:
            a = backend.find_head(r["head_block"])
            if a is not None and not _same(a, r):
                conn.execute("UPDATE Chain_Anchor SET status='failed', error=? WHERE anchor_id=?",
                             (f"the chain holds a different anchor for head {r['head_block']} (root {a.root[:12]}...)", r["anchor_id"]))
                out["failed"] += 1
                continue
            if r["status"] == "confirmed":
                if a is None:
                    conn.execute("UPDATE Chain_Anchor SET status='orphaned', error='removed by a chain reorganisation', confirmed_at=NULL WHERE anchor_id=?", (r["anchor_id"],))
                    out["orphaned"] += 1
                elif (a.index, a.block_number) != (r["chain_index"], r["chain_block"]):
                    conn.execute("UPDATE Chain_Anchor SET chain_index=?, chain_block=?, chain_hash=? WHERE anchor_id=?", (a.index, a.block_number, a.chain_hash, r["anchor_id"]))
                continue
            if a is not None:                                                  # ours, on chain
                if height - a.block_number + 1 >= cfg["confirmations"]:
                    conn.execute("UPDATE Chain_Anchor SET status='confirmed', chain_index=?, chain_block=?, chain_hash=?, confirmed_at=?, error=NULL WHERE anchor_id=?",
                                 (a.index, a.block_number, a.chain_hash, now, r["anchor_id"]))
                    out["confirmed"] += 1
                else:
                    conn.execute("UPDATE Chain_Anchor SET status='submitted', chain_index=?, chain_block=? WHERE anchor_id=?", (a.index, a.block_number, r["anchor_id"]))
                    out["waiting"] += 1
                continue
            rc = backend.receipt(r["tx_hash"]) if r["tx_hash"] else None
            if rc is not None and not rc.success:
                conn.execute("UPDATE Chain_Anchor SET status='failed', error=? WHERE anchor_id=?", (f"transaction reverted: {rc.error}", r["anchor_id"]))
                out["failed"] += 1
                continue
            started = r["submitted_at"] if r["submitted_at"] is not None else r["created_at"]
            limit = cfg["submit_timeout"] if r["tx_hash"] else cfg["prepare_timeout"]
            if rc is not None or now - started > limit:                        # mined but gone (reorg) or never mined / never sent
                conn.execute("UPDATE Chain_Anchor SET status='orphaned', error=? WHERE anchor_id=?",
                             ("transaction no longer on chain" if rc is not None else "transaction was dropped or never sent", r["anchor_id"]))
                out["orphaned"] += 1
            else:
                out["waiting"] += 1
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    return out


def sync(conn, backend, now):
    """The chain is the source of truth: take over any anchor it holds that the database has no row for (restored backup,
    a second operator, a crash that lost the row). Adopted rows are 'confirmed' with no tx hash; verify() then judges them
    like any other. Returns how many were adopted."""
    chain_id, contract, _ = _key(backend)
    n = backend.count()
    known = {r["chain_index"] for r in conn.execute("SELECT chain_index FROM Chain_Anchor WHERE chain_id=? AND contract=? AND chain_index IS NOT NULL AND status='confirmed'", (chain_id, contract))}
    if len(known) == n and all(i in known for i in range(n)):
        return 0
    adopted = 0
    for i in range(n):
        if i in known:
            continue
        a = backend.get(i)
        row = conn.execute("SELECT * FROM Chain_Anchor WHERE chain_id=? AND contract=? AND head_block=?", (chain_id, contract, a.head_block)).fetchone()
        if row is not None and row["status"] in IN_FLIGHT + ("confirmed",):
            continue                                                       # reconcile() owns these
        if row is None:
            conn.execute("INSERT INTO Chain_Anchor (chain_id, contract, head_block, record_count, root, head_hash, status, chain_index, chain_block, chain_hash, error, created_at, confirmed_at) "
                         "VALUES (?,?,?,?,?,?, 'confirmed', ?,?,?, 'adopted from the chain', ?, ?)", (chain_id, contract, a.head_block, a.record_count, a.root, a.head_hash, a.index, a.block_number, a.chain_hash, now, now))
        else:                                                              # an orphaned/failed row whose anchor is on chain after all
            conn.execute("UPDATE Chain_Anchor SET status='confirmed', record_count=?, root=?, head_hash=?, chain_index=?, chain_block=?, chain_hash=?, error='adopted from the chain', confirmed_at=? WHERE anchor_id=?",
                         (a.record_count, a.root, a.head_hash, a.index, a.block_number, a.chain_hash, now, row["anchor_id"]))
        adopted += 1
    conn.commit()
    return adopted


# ------------------------------------------------------------------------------------------------ verification
def verify(conn, backend, latest_only=False, source=None):
    """Compare the database with the chain for every confirmed anchor.

    -> {"verdict": "ok"|"tampered"|"no_anchors", "anchors": [...], "tamper_window": None | [after_block, up_to_block]}
    A bad anchor k with a good anchor j before it means the ledger changed somewhere in blocks (head_j, head_k]: the
    root at j commits to every block up to j, so those are intact. With no good anchor before it the window starts at 0."""
    source = source or LEDGER
    chain_id, contract, _ = _key(backend)
    rows = _rows(conn, chain_id, contract, "AND status = 'confirmed'")
    if latest_only:
        rows = rows[-1:]
    if not rows:
        return {"verdict": "no_anchors", "anchors": [], "tamper_window": None}
    roots = source.prefix_roots(conn, [r["head_block"] for r in rows])
    have = source.head_hashes(conn, [r["head_block"] for r in rows])
    counts = {r["head_block"]: source.count_upto(conn, r["head_block"]) for r in rows}
    results, last_good, window = [], 0, None
    for r in rows:
        on_chain = backend.find_head(r["head_block"])
        problems = []
        if on_chain is None:
            problems.append("the chain has no anchor for this head any more")
        else:
            if on_chain.root != r["root"] or on_chain.head_hash != r["head_hash"]:
                problems.append("the chain disagrees with the bookkeeping row")
            if roots[r["head_block"]] != on_chain.root:
                problems.append(f"the database {source.label} no longer hashes to the anchored root")
            if have.get(r["head_block"]) != on_chain.head_hash:
                problems.append("the head block's hash differs from the anchored one" if r["head_block"] in have else "the head block is missing from the database")
            if counts[r["head_block"]] != on_chain.record_count:
                problems.append(f"the database has {counts[r['head_block']]} blocks up to the head, the anchor covers {on_chain.record_count}")
        res = {"anchor_id": r["anchor_id"], "head_block": r["head_block"], "chain_index": r["chain_index"], "tx_hash": r["tx_hash"], "ok": not problems, "problems": problems}
        results.append(res)
        if not problems:
            last_good = r["head_block"]
        elif window is None:
            window = [last_good, r["head_block"]]
    return {"verdict": "ok" if window is None else "tampered", "anchors": results, "tamper_window": window}


# ------------------------------------------------------------------------------------------------ anchoring
def anchor_now(conn, backend, now, cfg=None, force=False, source=None):
    """One decision + at most one transaction. Returns {"action": ..., ...}; never raises for chain trouble."""
    cfg = cfg or DEFAULTS
    source = source or LEDGER
    try:
        chain_id, contract, _ = _key(backend)
        rec = reconcile(conn, backend, now, cfg)
        if _rows(conn, chain_id, contract, "AND status IN ('preparing','submitted')"):
            return {"action": "wait", "reason": "an anchor is already in flight", **rec}
        snap = source.snapshot(conn)
        if snap is None:
            return {"action": "skip", "reason": f"the {source.label} is empty"}
        done = _rows(conn, chain_id, contract, "AND status = 'confirmed'")
        last = done[-1] if done else None
        try:
            on_chain_head = backend.latest().head_block if backend.count() else 0
        except Revert:
            on_chain_head = 0
        floor = max(on_chain_head, last["head_block"] if last else 0)
        if snap["head_block"] <= floor:
            return {"action": "skip", "reason": "nothing new since the last anchor", "head_block": floor}
        new_blocks = snap["head_block"] - floor
        age = now - (last["confirmed_at"] or last["created_at"]) if last else 0
        due = force or new_blocks >= cfg["min_blocks"] or (last is not None and age >= cfg["min_interval"])
        if not due:
            return {"action": "skip", "reason": f"only {new_blocks} new blocks (need {cfg['min_blocks']}, or {int(cfg['min_interval'])}s since the last anchor)"}
        v = source.verify_chain(conn)
        if not v["ok"]:
            return {"action": "refused", "reason": f"the {source.label} does not verify; refusing to anchor it", "problems": [str(p)[:200] for p in v.get("problems", [])[:5]]}
        if done:
            prior = verify(conn, backend, latest_only=True, source=source)
            if prior["verdict"] == "tampered":
                return {"action": "refused", "reason": f"the {source.label} no longer matches the latest anchor; refusing to anchor over it", "tamper_window": prior["tamper_window"]}
        if conn.in_transaction:
            conn.commit()
        conn.begin_write("anchor")                                     # claim the head atomically: of two processes racing here, one wins
        existing = conn.execute("SELECT * FROM Chain_Anchor WHERE chain_id=? AND contract=? AND head_block=?", (chain_id, contract, snap["head_block"])).fetchone()
        if existing is not None and existing["status"] in IN_FLIGHT + ("confirmed",):
            conn.rollback()
            return {"action": "wait", "reason": "another process is anchoring this head"}
        if existing is None:
            conn.execute("INSERT INTO Chain_Anchor (chain_id, contract, head_block, record_count, root, head_hash, status, created_at) VALUES (?,?,?,?,?,?, 'preparing', ?)",
                         (chain_id, contract, snap["head_block"], snap["record_count"], snap["root"], snap["head_hash"], now))
        else:
            conn.execute("UPDATE Chain_Anchor SET status='preparing', root=?, head_hash=?, record_count=?, tx_hash=NULL, error=NULL, created_at=?, submitted_at=NULL, confirmed_at=NULL, "
                         "chain_index=NULL, chain_block=NULL, chain_hash=NULL WHERE anchor_id=?", (snap["root"], snap["head_hash"], snap["record_count"], now, existing["anchor_id"]))
        conn.commit()
        aid = conn.execute("SELECT anchor_id FROM Chain_Anchor WHERE chain_id=? AND contract=? AND head_block=?", (chain_id, contract, snap["head_block"])).fetchone()[0]
        try:
            tx = backend.submit(snap["root"], snap["head_block"], snap["head_hash"], snap["record_count"])
        except Revert as e:
            conn.execute("UPDATE Chain_Anchor SET status='failed', error=? WHERE anchor_id=?", (f"the contract refused it: {e}", aid))
            conn.commit()
            return {"action": "failed", "reason": str(e), "anchor_id": aid}
        except ChainError as e:
            conn.execute("UPDATE Chain_Anchor SET status='orphaned', error=? WHERE anchor_id=?", (f"not sent: {str(e)[:150]}", aid))
            conn.commit()
            return {"action": "unreachable", "reason": str(e)[:150], "anchor_id": aid}
        conn.execute("UPDATE Chain_Anchor SET status='submitted', tx_hash=?, submitted_at=? WHERE anchor_id=?", (tx, now, aid))
        conn.commit()
        rec = reconcile(conn, backend, now, cfg)
        row = conn.execute("SELECT status FROM Chain_Anchor WHERE anchor_id=?", (aid,)).fetchone()
        return {"action": "anchored", "anchor_id": aid, "head_block": snap["head_block"], "record_count": snap["record_count"], "root": snap["root"], "tx_hash": tx, "status": row["status"]}
    except ChainError as e:
        return {"action": "unreachable", "reason": str(e)[:150]}
    except dialect.OperationalError as e:                                   # another writer holds the database lock for too long
        return {"action": "wait", "reason": f"database busy: {str(e)[:80]}"}


# ------------------------------------------------------------------------------------------------ views
def status(conn, backend, source=None):
    ledger_head = (source or LEDGER).head(conn)
    out = {"ledger_head": ledger_head[0], "ledger_blocks": ledger_head[1], "reachable": True}
    try:
        chain_id, contract, height = _key(backend)
    except ChainError as e:
        return {**out, "reachable": False, "error": str(e)[:150]}
    rows = _rows(conn, chain_id, contract)
    last = next((r for r in reversed(rows) if r["status"] == "confirmed"), None)
    out.update(chain_id=chain_id, contract=contract, chain_height=height, kind=getattr(backend, "kind", "?"),
               anchors=len(rows), confirmed=sum(r["status"] == "confirmed" for r in rows),
               in_flight=sum(r["status"] in IN_FLIGHT for r in rows), problems=sum(r["status"] in ("failed", "orphaned") for r in rows),
               last_anchored_block=last["head_block"] if last else 0, unanchored_blocks=ledger_head[0] - (last["head_block"] if last else 0))
    try:
        out["on_chain_count"], out["on_chain_hash"] = backend.count(), backend.chain_hash()
    except ChainError as e:
        out.update(reachable=False, error=str(e)[:150])
    return out


def list_anchors(conn, backend, limit=100):
    chain_id, contract, _ = _key(backend)
    rows = conn.execute("SELECT * FROM Chain_Anchor WHERE chain_id=? AND contract=? ORDER BY head_block DESC LIMIT ?", (chain_id, contract, max(1, min(int(limit), 500)))).fetchall()
    return [dict(r) for r in rows]


def proof_for(conn, backend, block_id, source=None):
    """Inclusion proof of one ledger block under the EARLIEST confirmed anchor that covers it, checked against the chain."""
    chain_id, contract, _ = _key(backend)
    row = conn.execute("SELECT * FROM Chain_Anchor WHERE chain_id=? AND contract=? AND status='confirmed' AND head_block >= ? ORDER BY head_block LIMIT 1",
                       (chain_id, contract, block_id)).fetchone()
    if row is None:
        return None
    p = (source or LEDGER).proof(conn, block_id, row["head_block"])
    if p is None:
        return None
    on_chain = backend.find_head(row["head_block"])
    p["anchor"] = {"anchor_id": row["anchor_id"], "chain_id": chain_id, "contract": contract, "chain_index": row["chain_index"], "tx_hash": row["tx_hash"],
                   "head_block": row["head_block"], "root": row["root"], "chain_block": row["chain_block"]}
    p["valid"] = bool(on_chain is not None and p["root"] == on_chain.root and ledgertree.check_proof(p["record"], p["path"], on_chain.root))
    return p


def check_proof_on_chain(backend, proof):
    """For a proof received from someone else: the path must lead to a root that the chain really holds for that head."""
    try:
        if not ledgertree.check_proof(proof["record"], proof["path"], proof["root"]):
            return False
        ok, _ = backend.verify(proof["root"], int(proof["head_block"]), proof["head_hash"])
        return bool(ok)
    except (KeyError, TypeError, ValueError):
        return False
