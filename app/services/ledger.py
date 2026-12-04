"""Hash-chained trade ledger.

Every trade becomes a block:   hash = SHA-256( block_id | prev_hash | payload )
where payload is the canonical JSON of the trade (+ the time it was recorded). Changing or removing
any block breaks every later hash, and `verify_chain` also checks each block against the live
Credit_Transaction row, so editing the transaction table is detected too.

What this proves, honestly:
  * It detects accidental corruption and tampering by anyone who can't recompute the whole chain.
  * Someone with full write access to the database CAN rebuild the chain. The defence is to record
    the head hash somewhere else (an email, a screenshot, a git commit): any rewrite changes it.
  * Trades that pre-date the ledger are 'backfilled' at migration time and labelled as such;
    they can't be proven unaltered before that moment.
"""
import hashlib
import json

GENESIS = "0" * 64
VERSION = 1
_TRADE_COLUMNS = ("transaction_id", "seller_est_id", "buyer_est_id",
                  "credit_amount", "price_per_credit", "total_amount")


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def block_hash(block_id, prev_hash, payload):
    return hashlib.sha256(f"{block_id}|{prev_hash}|{payload}".encode("utf-8")).hexdigest()


def _trade_row(conn, transaction_id):
    return conn.execute(
        f"SELECT {', '.join(_TRADE_COLUMNS)} FROM Credit_Transaction WHERE transaction_id = ?",
        (transaction_id,)).fetchone()


def append_trade(conn, transaction_id, source="live"):
    """Append the block for one trade. Must run inside the caller's write transaction
    (the trading engine's BEGIN IMMEDIATE), which is what serialises chain growth."""
    row = _trade_row(conn, transaction_id)
    if row is None:
        raise ValueError(f"transaction {transaction_id} does not exist")
    last = conn.execute("SELECT block_id, hash FROM Trade_Block ORDER BY block_id DESC LIMIT 1").fetchone()
    block_id = last["block_id"] + 1 if last else 1
    prev = last["hash"] if last else GENESIS
    ts = conn.execute("SELECT strftime('%Y-%m-%d %H:%M:%S', 'now')").fetchone()[0]

    payload = canonical({**{c: row[c] for c in _TRADE_COLUMNS}, "ts": ts, "source": source, "v": VERSION})
    h = block_hash(block_id, prev, payload)
    conn.execute(
        "INSERT INTO Trade_Block (block_id, transaction_id, prev_hash, payload, hash) VALUES (?, ?, ?, ?, ?)",
        (block_id, transaction_id, prev, payload, h))
    return {"block_id": block_id, "hash": h}


def backfill(conn):
    """One-time migration: ledger trades that pre-date the ledger. Runs ONLY while the chain is empty,
    so a later startup can never quietly 'legitimise' a transaction that was inserted behind the app's back."""
    if conn.execute("SELECT 1 FROM Trade_Block LIMIT 1").fetchone():
        return 0
    ids = [r[0] for r in conn.execute("SELECT transaction_id FROM Credit_Transaction ORDER BY transaction_id")]
    for tid in ids:
        append_trade(conn, tid, source="backfill")
    conn.commit()
    return len(ids)


def verify_chain(conn, max_problems=50):
    """Re-derive everything. Returns {ok, blocks, head, unledgered, problems}."""
    problems = []

    def bad(msg):
        if len(problems) < max_problems:
            problems.append(msg)

    live = {r["transaction_id"]: r for r in conn.execute(
        f"SELECT {', '.join(_TRADE_COLUMNS)} FROM Credit_Transaction")}
    blocks = conn.execute(
        "SELECT block_id, transaction_id, prev_hash, payload, hash FROM Trade_Block ORDER BY block_id").fetchall()

    prev, expected_id, seen = GENESIS, 1, set()
    for b in blocks:
        bid = b["block_id"]
        if bid != expected_id:
            bad(f"block numbering broken: expected {expected_id}, found {bid} (a block was removed or inserted)")
            expected_id = bid
        expected_id += 1
        if b["prev_hash"] != prev:
            bad(f"block {bid}: prev_hash does not match the previous block")
        if block_hash(bid, b["prev_hash"], b["payload"]) != b["hash"]:
            bad(f"block {bid}: hash does not match its contents (block was altered)")

        try:
            payload = json.loads(b["payload"])
        except ValueError:
            bad(f"block {bid}: payload is not valid JSON")
            prev = b["hash"]
            continue

        tid = b["transaction_id"]
        if payload.get("transaction_id") != tid:
            bad(f"block {bid}: payload belongs to a different transaction")
        if tid in seen:
            bad(f"block {bid}: transaction {tid} appears twice")
        seen.add(tid)

        row = live.get(tid)
        if row is None:
            bad(f"block {bid}: transaction {tid} no longer exists")
        else:
            changed = [c for c in _TRADE_COLUMNS if payload.get(c) != row[c]]
            if changed:
                bad(f"transaction {tid}: {', '.join(changed)} changed after it was ledgered")
        prev = b["hash"]

    unledgered = sorted(set(live) - seen)
    if unledgered:
        bad(f"{len(unledgered)} transaction(s) have no ledger block (first: {unledgered[0]})")

    return {"ok": not problems, "blocks": len(blocks), "head": prev, "unledgered": len(unledgered),
            "problems": problems}


def recent_blocks(conn, limit=25):
    """Newest first, with the trade details decoded for display."""
    names = {r[0]: r[1] for r in conn.execute("SELECT est_id, est_name FROM Establishment")}
    out = []
    for b in conn.execute(
            "SELECT block_id, prev_hash, payload, hash FROM Trade_Block ORDER BY block_id DESC LIMIT ?", (limit,)):
        p = json.loads(b["payload"])
        out.append({
            "block_id": b["block_id"], "hash": b["hash"], "prev_hash": b["prev_hash"],
            "transaction_id": p["transaction_id"], "seller": names.get(p["seller_est_id"], p["seller_est_id"]),
            "buyer": names.get(p["buyer_est_id"], p["buyer_est_id"]), "credits": p["credit_amount"],
            "price": p["price_per_credit"], "total": p["total_amount"], "recorded_at": p["ts"],
            "source": p["source"]})
    return out
