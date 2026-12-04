"""Carbon-credit lifecycle: request -> approval (a second person) -> issuance -> transfer -> retirement.

One unit is 1 tCO2e. Every unit has a serial number. A batch owns a contiguous serial range; holdings are immutable sub-ranges.
A partial transfer or retirement SUPERSEDES the old holding and creates new ones, so nothing is ever edited in place, and every
change is also a row in Credit_Event, hash-chained like the trade ledger.

What makes a credit real here (and what does not):
  * source 'verified'      needs an approved request (four eyes, enforced by a CHECK), every Emission_Calc record of the vintage
                           verified and none simulated, and a quantity within the establishment's allowance surplus.
  * source 'simulated'     demo credits for the simulated market; labelled everywhere and never counted as verified.
  * source 'legacy_opening' balances that existed before this lifecycle; carried over, visibly unverified.
This is an internally consistent, tamper-evident process. It is NOT a registry: it has no accredited methodology or independent
verifier, so nothing issued here is a certified offset.

Writers take the 'lifecycle' named write lock; each public mutating call commits (or rolls back) itself.
"""
import datetime
import hashlib

from . import ledger

GENESIS = "0" * 64
LOCK = "lifecycle"
METHOD = "allowance-surplus-verified-1"
MAX_QTY = 10_000_000
UNVERIFIED_SOURCES = ("simulated", "legacy_opening")


class CreditError(ValueError):
    """A refused operation (the message is safe to show to the user)."""


# ----------------------------------------------------------------------------------------------------- helpers
def serial_label(vintage, start, end):
    return "CX-%04d-%09d" % (vintage, start) + ("" if start == end else "-%09d" % end)


def _now(conn):
    return conn.execute("SELECT strftime('%Y-%m-%d %H:%M:%S', 'now')").fetchone()[0]


def _qty(value, what="quantity"):
    if isinstance(value, bool) or not isinstance(value, int):
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        else:
            raise CreditError(f"{what} must be a whole number of tonnes")
    if value < 1 or value > MAX_QTY:
        raise CreditError(f"{what} must be between 1 and {MAX_QTY}")
    return value


def _actor(actor):
    actor = str(actor or "").strip()
    if not actor:
        raise CreditError("an acting user is required")
    return actor


def _exists(conn, est_id):
    if conn.execute("SELECT 1 FROM Establishment WHERE est_id = ?", (est_id,)).fetchone() is None:
        raise CreditError("no such establishment")


class _Tx:
    """BEGIN (named write lock) ... COMMIT, or ROLLBACK on any error.

    nested=True joins a transaction the caller already opened (the trading engine settles a trade and moves the serials in ONE
    transaction): it takes the lifecycle lock as the SECOND lock (the trade holds 'ledger' first) and leaves commit/rollback to the caller."""
    def __init__(self, conn, nested=False):
        self.conn, self.nested = conn, nested

    def __enter__(self):
        if self.nested:
            if not self.conn.in_transaction:
                raise CreditError("a nested lifecycle operation needs the caller's open write transaction")
            self.conn.also_lock(LOCK)
            return self.conn
        if self.conn.in_transaction:
            self.conn.commit()
        self.conn.begin_write(LOCK)
        return self.conn

    def __exit__(self, et, e, tb):
        if self.nested:
            return False
        if et is None:
            self.conn.commit()
        else:
            self.conn.rollback()
        return False


def sync_wallet(conn, est_id=None):
    """Make Credit_Wallet a projection of the holdings: available_credit = units held, generated_credit = units issued to the
    establishment. reserved_credit (units locked behind open listings and auctions) belongs to the market and is left alone.
    Called by every lifecycle write, in the same transaction."""
    where, args = ("", ()) if est_id is None else (" WHERE est_id = ?", (est_id,))
    conn.execute(
        "UPDATE Credit_Wallet SET "
        "available_credit = COALESCE((SELECT SUM(h.serial_end - h.serial_start + 1) FROM Credit_Holding h "
        "                             WHERE h.owner_est_id = Credit_Wallet.est_id AND h.status = 'active'), 0), "
        "generated_credit = COALESCE((SELECT SUM(b.quantity) FROM Credit_Batch b WHERE b.est_id = Credit_Wallet.est_id), 0), "
        "updated_at = CURRENT_TIMESTAMP" + where, args)


def _event_hash(prev, payload):
    return hashlib.sha256(("cx-credit-event/1|%s|%s" % (prev, payload)).encode("utf-8")).hexdigest()


def _append_event(conn, etype, batch_id, frm, to, start, end, actor, ref):
    last = conn.execute("SELECT hash FROM Credit_Event ORDER BY event_id DESC LIMIT 1").fetchone()
    prev = last[0] if last else GENESIS
    ts = _now(conn)
    qty = end - start + 1
    payload = ledger.canonical({"type": etype, "batch": batch_id, "from": frm, "to": to, "start": start, "end": end, "qty": qty,
                                "actor": actor, "ref": ref, "ts": ts})
    conn.execute("INSERT INTO Credit_Event (event_type, batch_id, from_est, to_est, serial_start, serial_end, quantity, actor, ref, "
                 "created_at, prev_hash, hash) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                 (etype, batch_id, frm, to, start, end, qty, actor, ref, ts, prev, _event_hash(prev, payload)))


# ----------------------------------------------------------------------------------------------------- eligibility
def eligibility(conn, est_id, vintage):
    """What an establishment could be issued for a vintage, and what blocks it. Read-only."""
    _exists(conn, est_id)
    from . import compliance                                  # the surplus of a vintage is that year's allowance less that year's emissions
    pos = compliance.position(conn, est_id, vintage)
    surplus_t = float(pos["surplus_t"])
    issued, pending = pos["issued_t"], pos["pending_t"]
    year, origin = str(int(vintage)), pos["origin"]
    rows = conn.execute(
        "SELECT c.provenance AS p, c.verification_status AS s, c.input_hash AS ih, "
        "(SELECT decision FROM Calc_Review x WHERE x.calc_id = c.calc_id ORDER BY x.review_id DESC LIMIT 1) AS d, "
        "(SELECT input_hash FROM Calc_Review x WHERE x.calc_id = c.calc_id ORDER BY x.review_id DESC LIMIT 1) AS h "
        "FROM Emission_Calc c WHERE c.est_id = ? AND c.origin = ? AND c.scope IN (1, 2) AND SUBSTR(c.period, 1, 4) = ?",
        (est_id, origin, year)).fetchall()
    total = len(rows)
    # verified means: marked verified AND the latest review verified exactly these inputs (a flag alone is not enough)
    unverified = sum(1 for r in rows if not (r["s"] == "verified" and r["d"] == "verified" and r["h"] == r["ih"]))
    simulated = sum(1 for r in rows if r["p"] == "simulated")
    raw = int(max(surplus_t, 0.0)) - int(issued) - int(pending)            # negative if the surplus has shrunk below what is already claimed
    headroom = max(0, raw)
    data_blockers = []
    if total == 0:
        data_blockers.append("no emission records for that vintage")
    if unverified:
        data_blockers.append(f"{unverified} emission record(s) of that vintage are not verified")
    if simulated:
        data_blockers.append("the emission data is simulated")
    blockers = data_blockers + (["no allowance surplus left to issue against"] if headroom <= 0 else [])
    return {"est_id": est_id, "vintage": int(vintage), "surplus_t": surplus_t, "issued_t": int(issued), "pending_t": int(pending),
            "headroom_t": headroom, "headroom_raw": raw, "records": total, "unverified_records": unverified, "simulated_records": simulated,
            "data_blockers": data_blockers, "eligible": not blockers, "blockers": blockers}


def _evidence(conn, est_id, vintage):
    from . import compliance
    origin = compliance.source_rows(conn, est_id, vintage)[0]
    rows = conn.execute("SELECT calc_id, input_hash FROM Emission_Calc WHERE est_id = ? AND origin = ? AND scope IN (1, 2) "
                        "AND SUBSTR(period, 1, 4) = ? ORDER BY calc_id", (est_id, origin, str(int(vintage)))).fetchall()
    return hashlib.sha256("|".join("%d:%s" % (r["calc_id"], r["input_hash"]) for r in rows).encode()).hexdigest()


# ----------------------------------------------------------------------------------------------------- issuance
def request_issuance(conn, est_id, vintage, quantity, requested_by, today=None):
    quantity, requested_by = _qty(quantity), _actor(requested_by)
    vintage = int(vintage)
    year = (today or datetime.datetime.now(datetime.timezone.utc)).year
    if vintage < 2000 or vintage > year:
        raise CreditError(f"vintage must be between 2000 and {year}")
    with _Tx(conn):
        e = eligibility(conn, est_id, vintage)
        if not e["eligible"]:
            raise CreditError("not eligible: " + "; ".join(e["blockers"]))
        if quantity > e["headroom_t"]:
            raise CreditError(f"only {e['headroom_t']} t can still be issued against this establishment's allowance surplus")
        return conn.execute("INSERT INTO Credit_Request (est_id, vintage, quantity, requested_by) VALUES (?,?,?,?)",
                            (est_id, vintage, quantity, requested_by)).lastrowid


def _next_serial(conn):
    return (conn.execute("SELECT COALESCE(MAX(serial_end), 0) FROM Credit_Batch").fetchone()[0]) + 1


def _create_batch(conn, est_id, vintage, quantity, source, request_id, evidence, actor):
    start = _next_serial(conn)
    end = start + quantity - 1
    batch_id = conn.execute(
        "INSERT INTO Credit_Batch (est_id, vintage, quantity, serial_start, serial_end, source, request_id, methodology, evidence, issued_by) "
        "VALUES (?,?,?,?,?,?,?,?,?,?)", (est_id, vintage, quantity, start, end, source, request_id, METHOD if source == "verified" else source,
                                         evidence, actor)).lastrowid
    conn.execute("INSERT INTO Credit_Holding (batch_id, owner_est_id, serial_start, serial_end) VALUES (?,?,?,?)", (batch_id, est_id, start, end))
    _append_event(conn, "issue", batch_id, None, est_id, start, end, actor, "request:%s" % request_id if request_id else source)
    sync_wallet(conn, est_id)
    return batch_id


def decide(conn, request_id, approver, approve=True, note=None):
    """Approve (issuing the batch) or reject a pending request. The approver must be a different person from the requester.
    Returns the batch id on approval, None on rejection."""
    approver = _actor(approver)
    with _Tx(conn):
        req = conn.execute("SELECT * FROM Credit_Request WHERE request_id = ?", (request_id,)).fetchone()
        if req is None:
            raise CreditError("no such request")
        if req["status"] != "pending":
            raise CreditError("this request has already been decided")
        if approver == req["requested_by"]:
            raise CreditError("a request cannot be approved by the person who made it")
        if not approve:
            conn.execute("UPDATE Credit_Request SET status = 'rejected', decided_by = ?, decided_at = ?, note = ? WHERE request_id = ?",
                         (approver, _now(conn), note, request_id))
            return None
        e = eligibility(conn, req["est_id"], req["vintage"])
        if e["data_blockers"]:
            raise CreditError("no longer eligible: " + "; ".join(e["data_blockers"]))
        if e["headroom_raw"] < 0:                           # this request's own quantity is already inside `pending`
            raise CreditError("the allowance surplus no longer covers what has been requested")
        batch = _create_batch(conn, req["est_id"], req["vintage"], req["quantity"], "verified", request_id,
                              _evidence(conn, req["est_id"], req["vintage"]), approver)
        conn.execute("UPDATE Credit_Request SET status = 'approved', decided_by = ?, decided_at = ?, note = ? WHERE request_id = ?",
                     (approver, _now(conn), note, request_id))
        return batch


def issue_unverified(conn, est_id, quantity, vintage, source, actor, nested=False):
    """Credits that are NOT verified: demo balances for the simulated market, or pre-lifecycle balances carried over.
    nested=True joins the caller's open transaction instead of committing on its own."""
    if source not in UNVERIFIED_SOURCES:
        raise CreditError("source must be one of: " + ", ".join(UNVERIFIED_SOURCES))
    quantity, actor = _qty(quantity), _actor(actor)
    with _Tx(conn, nested):
        _exists(conn, est_id)
        return _create_batch(conn, est_id, int(vintage), quantity, source, None, "none: " + source, actor)


# ----------------------------------------------------------------------------------------------------- movement
def balance(conn, est_id):
    """Units currently held (active) and units ever retired by this establishment."""
    held = conn.execute("SELECT COALESCE(SUM(serial_end - serial_start + 1), 0) FROM Credit_Holding WHERE owner_est_id = ? AND status = 'active'",
                        (est_id,)).fetchone()[0]
    ret = conn.execute("SELECT COALESCE(SUM(quantity), 0) FROM Credit_Retirement WHERE est_id = ?", (est_id,)).fetchone()[0]
    by = conn.execute("SELECT b.source, COALESCE(SUM(h.serial_end - h.serial_start + 1), 0) FROM Credit_Holding h JOIN Credit_Batch b ON b.batch_id = h.batch_id "
                      "WHERE h.owner_est_id = ? AND h.status = 'active' GROUP BY b.source", (est_id,)).fetchall()
    return {"est_id": est_id, "held": int(held), "retired": int(ret), "held_by_source": {r[0]: int(r[1]) for r in by}}


def free_units(conn, est_id):
    """Units held and not locked behind an open listing or auction (the market's reserved_credit)."""
    held = conn.execute("SELECT COALESCE(SUM(serial_end - serial_start + 1), 0) FROM Credit_Holding WHERE owner_est_id = ? AND status = 'active'",
                        (est_id,)).fetchone()[0]
    r = conn.execute("SELECT reserved_credit FROM Credit_Wallet WHERE est_id = ?", (est_id,)).fetchone()
    return int(held - (r[0] if r else 0) + 1e-9)


def holdings(conn, est_id):
    rows = conn.execute("SELECT h.holding_id, h.batch_id, h.serial_start, h.serial_end, b.vintage, b.source, b.est_id AS issuer FROM Credit_Holding h "
                        "JOIN Credit_Batch b ON b.batch_id = h.batch_id WHERE h.owner_est_id = ? AND h.status = 'active' ORDER BY h.serial_start",
                        (est_id,)).fetchall()
    return [dict(r, serial=serial_label(r["vintage"], r["serial_start"], r["serial_end"]), quantity=r["serial_end"] - r["serial_start"] + 1) for r in rows]


def _take(conn, owner, quantity):
    """Consume `quantity` units from the owner's oldest serials. Returns [(batch_id, start, end), ...] taken. Supersedes touched holdings
    and re-creates the untouched remainder as new active holdings owned by the same establishment."""
    rows = conn.execute("SELECT holding_id, batch_id, serial_start, serial_end FROM Credit_Holding WHERE owner_est_id = ? AND status = 'active' "
                        "ORDER BY serial_start", (owner,)).fetchall()
    have = sum(r["serial_end"] - r["serial_start"] + 1 for r in rows)
    if have < quantity:
        raise CreditError(f"insufficient credits: {have} held, {quantity} requested")
    left, taken = quantity, []
    for r in rows:
        if left == 0:
            break
        size = r["serial_end"] - r["serial_start"] + 1
        use = min(size, left)
        conn.execute("UPDATE Credit_Holding SET status = 'superseded' WHERE holding_id = ?", (r["holding_id"],))
        a, b = r["serial_start"], r["serial_start"] + use - 1
        taken.append((r["batch_id"], a, b))
        if use < size:
            conn.execute("INSERT INTO Credit_Holding (batch_id, owner_est_id, serial_start, serial_end) VALUES (?,?,?,?)", (r["batch_id"], owner, b + 1, r["serial_end"]))
        left -= use
    return taken


def transfer(conn, from_est, to_est, quantity, actor, ref=None, nested=False):
    """Move `quantity` whole tonnes, oldest serials first. nested=True runs inside the caller's open transaction (the market settles a
    trade and the serials together); the caller then commits or rolls back."""
    quantity, actor = _qty(quantity), _actor(actor)
    if from_est == to_est:
        raise CreditError("seller and buyer are the same establishment")
    with _Tx(conn, nested):
        _exists(conn, from_est)
        _exists(conn, to_est)
        taken = _take(conn, from_est, quantity)
        for batch_id, a, b in taken:
            conn.execute("INSERT INTO Credit_Holding (batch_id, owner_est_id, serial_start, serial_end) VALUES (?,?,?,?)", (batch_id, to_est, a, b))
            _append_event(conn, "transfer", batch_id, from_est, to_est, a, b, actor, ref)
        sync_wallet(conn, from_est)
        sync_wallet(conn, to_est)
        return [(a, b) for _, a, b in taken]


def retire(conn, est_id, quantity, beneficiary, reason, actor, nested=False):
    """Permanently remove credits from circulation on behalf of `beneficiary`. Retired units can never move again."""
    quantity, actor = _qty(quantity), _actor(actor)
    beneficiary, reason = str(beneficiary or "").strip(), str(reason or "").strip()
    if not beneficiary or not reason:
        raise CreditError("a retirement needs a beneficiary and a reason")
    if len(beneficiary) > 200 or len(reason) > 500:
        raise CreditError("beneficiary or reason is too long")
    with _Tx(conn, nested):
        _exists(conn, est_id)
        free = free_units(conn, est_id)
        if quantity > free:
            raise CreditError(f"insufficient credits: {free} free to retire, {quantity} requested (units behind open listings and auctions cannot be retired)")
        taken = _take(conn, est_id, quantity)
        rid = conn.execute("INSERT INTO Credit_Retirement (est_id, quantity, beneficiary, reason, retired_by) VALUES (?,?,?,?,?)",
                           (est_id, quantity, beneficiary, reason, actor)).lastrowid
        for batch_id, a, b in taken:
            conn.execute("INSERT INTO Credit_Holding (batch_id, owner_est_id, serial_start, serial_end, status) VALUES (?,?,?,?, 'retired')", (batch_id, est_id, a, b))
            _append_event(conn, "retire", batch_id, est_id, None, a, b, actor, "retirement:%d" % rid)
        sync_wallet(conn, est_id)
        return rid


# ----------------------------------------------------------------------------------------------------- verification
def verify(conn):
    """Re-derive every invariant from the rows. Read-only. Returns {'ok': bool, 'problems': [...], counts}."""
    problems = []
    # 1. the event chain
    prev, n = GENESIS, 0
    for e in conn.execute("SELECT * FROM Credit_Event ORDER BY event_id").fetchall():
        n += 1
        payload = ledger.canonical({"type": e["event_type"], "batch": e["batch_id"], "from": e["from_est"], "to": e["to_est"], "start": e["serial_start"],
                                    "end": e["serial_end"], "qty": e["quantity"], "actor": e["actor"], "ref": e["ref"], "ts": e["created_at"]})
        if e["prev_hash"] != prev:
            problems.append(f"event {e['event_id']}: chain broken (prev_hash)")
        if e["hash"] != _event_hash(e["prev_hash"], payload):
            problems.append(f"event {e['event_id']}: contents do not match their hash")
        prev = e["hash"]
    # 2. batches are disjoint and consistent
    batches = conn.execute("SELECT * FROM Credit_Batch ORDER BY serial_start").fetchall()
    last_end = 0
    for b in batches:
        if b["serial_start"] <= last_end:
            problems.append(f"batch {b['batch_id']}: serial range overlaps an earlier batch")
        last_end = max(last_end, b["serial_end"])
        # 3. holdings of a batch: the non-superseded ones partition the batch exactly
        hs = conn.execute("SELECT serial_start, serial_end, status FROM Credit_Holding WHERE batch_id = ? AND status <> 'superseded' ORDER BY serial_start",
                          (b["batch_id"],)).fetchall()
        expect = b["serial_start"]
        for h in hs:
            if h["serial_start"] != expect:
                problems.append(f"batch {b['batch_id']}: gap or overlap at serial {expect}")
                break
            expect = h["serial_end"] + 1
        else:
            if expect != b["serial_end"] + 1:
                problems.append(f"batch {b['batch_id']}: holdings do not cover the whole batch")
        # 4. an issue event exists exactly once
        if conn.execute("SELECT COUNT(*) FROM Credit_Event WHERE batch_id = ? AND event_type = 'issue'", (b["batch_id"],)).fetchone()[0] != 1:
            problems.append(f"batch {b['batch_id']}: missing or duplicate issue event")
        if b["source"] == "verified":
            r = conn.execute("SELECT status, quantity, est_id FROM Credit_Request WHERE request_id = ?", (b["request_id"],)).fetchone()
            if r is None or r["status"] != "approved" or r["quantity"] != b["quantity"] or r["est_id"] != b["est_id"]:
                problems.append(f"batch {b['batch_id']}: not backed by a matching approved request")
    # 5. balances by replaying events agree with the holdings
    replay = {}
    for e in conn.execute("SELECT event_type, from_est, to_est, quantity FROM Credit_Event ORDER BY event_id").fetchall():
        if e["from_est"] is not None:
            replay[e["from_est"]] = replay.get(e["from_est"], 0) - e["quantity"]
        if e["to_est"] is not None:
            replay[e["to_est"]] = replay.get(e["to_est"], 0) + e["quantity"]
    actual = {r[0]: int(r[1]) for r in conn.execute("SELECT owner_est_id, SUM(serial_end - serial_start + 1) FROM Credit_Holding WHERE status = 'active' GROUP BY owner_est_id")}
    for est in set(replay) | set(actual):
        if replay.get(est, 0) != actual.get(est, 0):
            problems.append(f"establishment {est}: events say {replay.get(est, 0)} held, holdings say {actual.get(est, 0)}")
    # 6. retirements match retired holdings
    a = conn.execute("SELECT COALESCE(SUM(quantity), 0) FROM Credit_Retirement").fetchone()[0]
    b = conn.execute("SELECT COALESCE(SUM(serial_end - serial_start + 1), 0) FROM Credit_Holding WHERE status = 'retired'").fetchone()[0]
    if a != b:
        problems.append(f"retirements record {a} units but {b} are retired")
    # 7. the wallet is only a projection: units held, units issued, and reservations that fit inside what is held
    held_by = actual
    issued = {r[0]: int(r[1]) for r in conn.execute("SELECT est_id, SUM(quantity) FROM Credit_Batch GROUP BY est_id")}
    for w in conn.execute("SELECT est_id, available_credit, reserved_credit, generated_credit FROM Credit_Wallet").fetchall():
        est = w["est_id"]
        if abs(w["available_credit"] - held_by.get(est, 0)) > 1e-6:
            problems.append(f"establishment {est}: wallet shows {w['available_credit']} but {held_by.get(est, 0)} units are held")
        if abs(w["generated_credit"] - issued.get(est, 0)) > 1e-6:
            problems.append(f"establishment {est}: wallet generated {w['generated_credit']} but {issued.get(est, 0)} units were issued")
        if w["reserved_credit"] > held_by.get(est, 0) + 1e-6:
            problems.append(f"establishment {est}: {w['reserved_credit']} reserved but only {held_by.get(est, 0)} held")
    return {"ok": not problems, "problems": problems[:20], "events": n, "batches": len(batches), "head": prev}


# ----------------------------------------------------------------------------------------------------- migration
def adopt_legacy(conn, vintage=None):
    """Carry pre-lifecycle wallet balances into serial-numbered holdings, once: an establishment that holds a positive wallet balance
    but has never had a batch, holding or event is issued that many whole tonnes as a `legacy_opening` batch (unverified, labelled).
    The fraction below one tonne is dropped. Idempotent; commits nothing (the caller owns the transaction). Returns [(est_id, units)]."""
    done = []
    year = int(vintage or conn.execute("SELECT strftime('%Y', 'now')").fetchone()[0])
    rows = conn.execute("SELECT w.est_id, w.available_credit, w.reserved_credit FROM Credit_Wallet w WHERE w.available_credit > 0 AND NOT EXISTS "
                        "(SELECT 1 FROM Credit_Batch b WHERE b.est_id = w.est_id) AND NOT EXISTS "
                        "(SELECT 1 FROM Credit_Holding h WHERE h.owner_est_id = w.est_id) ORDER BY w.est_id").fetchall()
    for r in rows:
        units = int(r["available_credit"] + 1e-9)
        if r["reserved_credit"] > units:                      # keep open listings backed: round up to cover what is reserved
            units = int(-(-r["reserved_credit"] // 1))
        if units >= 1:
            _create_batch(conn, r["est_id"], year, units, "legacy_opening", None, "none: legacy_opening", "migration")
            done.append((r["est_id"], units))
    sync_wallet(conn)
    return done


def cancel_fractional_orders(conn):
    """Credits now trade in whole tonnes, so an open order or auction that still has a fraction of a tonne left (from before the
    lifecycle) could never be filled. Cancel those, release their reservations, and return how many were cancelled. Caller commits."""
    frac = "ABS(remaining_credit - ROUND(remaining_credit)) > 1e-9"          # ROUND(), not a CAST: PostgreSQL rounds a cast, SQLite truncates
    n = 0
    sellers = {r[0] for r in conn.execute(f"SELECT seller_est_id FROM Credit_Listing WHERE status = 'Active' AND {frac}").fetchall()}
    sellers |= {r[0] for r in conn.execute(f"SELECT seller_est_id FROM Credit_Auction WHERE status = 'Active' AND {frac}").fetchall()}
    n += conn.execute(f"UPDATE Credit_Listing SET status = 'Cancelled' WHERE status = 'Active' AND {frac}").rowcount
    n += conn.execute(f"UPDATE Credit_Auction SET status = 'Cancelled' WHERE status = 'Active' AND {frac}").rowcount
    n += conn.execute(f"UPDATE Credit_Bid SET status = 'Cancelled' WHERE status = 'Open' AND {frac}").rowcount
    for est in sellers:
        conn.execute("UPDATE Credit_Wallet SET reserved_credit = "
                     "COALESCE((SELECT SUM(remaining_credit) FROM Credit_Listing WHERE seller_est_id = ? AND status = 'Active'), 0) + "
                     "COALESCE((SELECT SUM(remaining_credit) FROM Credit_Auction WHERE seller_est_id = ? AND status = 'Active'), 0) "
                     "WHERE est_id = ?", (est, est, est))
    return n


# ----------------------------------------------------------------------------------------------------- presentation
def ribbons(conn, est_id):
    """For every batch the establishment holds (or held and retired) a to-scale breakdown of the whole batch into serial ranges:
    kind is the batch's source when the range is held by this establishment, 'gone' when retired, 'other' when somebody else holds it."""
    out = []
    for b in conn.execute("SELECT * FROM Credit_Batch WHERE batch_id IN (SELECT batch_id FROM Credit_Holding WHERE owner_est_id = ? AND status <> 'superseded') "
                          "ORDER BY serial_start", (est_id,)).fetchall():
        segs = []
        for h in conn.execute("SELECT owner_est_id, serial_start, serial_end, status FROM Credit_Holding WHERE batch_id = ? AND status <> 'superseded' "
                              "ORDER BY serial_start", (b["batch_id"],)).fetchall():
            kind = "gone" if h["status"] == "retired" else (b["source"] if h["owner_est_id"] == est_id else "other")
            units = h["serial_end"] - h["serial_start"] + 1
            if segs and segs[-1]["kind"] == kind and segs[-1]["end"] + 1 == h["serial_start"]:
                segs[-1]["end"], segs[-1]["units"] = h["serial_end"], segs[-1]["units"] + units
            else:
                segs.append({"kind": kind, "start": h["serial_start"], "end": h["serial_end"], "units": units})
        for s in segs:
            s["label"] = serial_label(b["vintage"], s["start"], s["end"])
        mine = sum(s["units"] for s in segs if s["kind"] == b["source"])
        out.append({"batch_id": b["batch_id"], "vintage": b["vintage"], "source": b["source"], "quantity": b["quantity"], "issuer": b["est_id"],
                    "label": serial_label(b["vintage"], b["serial_start"], b["serial_end"]), "segments": segs, "mine": mine})
    return out
