"""Books-and-records invariants. Used by the tests after every operation and
available to an admin health check later. Returns human-readable problems ([] = healthy)."""

from . import credits, ledger

TOL = 1e-6


def check_invariants(conn):
    problems = []

    for w in conn.execute("""
        SELECT w.est_id, w.available_credit AS avail, w.reserved_credit AS reserved,
               COALESCE((SELECT SUM(l.remaining_credit) FROM Credit_Listing l
                         WHERE l.seller_est_id = w.est_id AND l.status = 'Active'), 0)
               + COALESCE((SELECT SUM(a.remaining_credit) FROM Credit_Auction a
                           WHERE a.seller_est_id = w.est_id AND a.status = 'Active'), 0) AS listed
        FROM Credit_Wallet w"""):
        if abs(w["reserved"] - w["listed"]) > TOL:
            problems.append(f"est {w['est_id']}: reserved {w['reserved']} != active listings + auctions {w['listed']}")
        if w["avail"] + TOL < w["reserved"]:
            problems.append(f"est {w['est_id']}: available {w['avail']} < reserved {w['reserved']}")
        if w["avail"] < 0 or w["reserved"] < 0:
            problems.append(f"est {w['est_id']}: negative balance")

    for l in conn.execute("SELECT listing_id, status, remaining_credit r, credit_amount a FROM Credit_Listing"):
        if l["status"] == "Active" and l["r"] <= TOL:
            problems.append(f"listing {l['listing_id']}: Active but empty")
        if l["status"] == "Sold" and l["r"] > TOL:
            problems.append(f"listing {l['listing_id']}: Sold but {l['r']} remaining")
        if l["r"] > l["a"] + TOL:
            problems.append(f"listing {l['listing_id']}: remaining exceeds amount")

    for b in conn.execute("SELECT bid_id, status, remaining_credit r FROM Credit_Bid"):
        if b["status"] == "Open" and b["r"] <= TOL:
            problems.append(f"bid {b['bid_id']}: Open but empty")
        if b["status"] == "Filled" and b["r"] > TOL:
            problems.append(f"bid {b['bid_id']}: Filled but {b['r']} remaining")

    # Every trade must have both ledger legs.
    missing = conn.execute("""
        SELECT COUNT(*) FROM Credit_Transaction t
        WHERE (SELECT COUNT(*) FROM Credit_Ledger g
               WHERE g.description IN ('Credits sold in transaction ' || t.transaction_id,
                                       'Credits purchased in transaction ' || t.transaction_id)) != 2
    """).fetchone()[0]
    if missing:
        problems.append(f"{missing} transaction(s) without both ledger entries")

    chain = ledger.verify_chain(conn)
    problems.extend(f"trade ledger: {p}" for p in chain["problems"])
    lifecycle = credits.verify(conn)                   # serial holdings, their event chain and the wallet projection
    problems.extend(f"credit lifecycle: {p}" for p in lifecycle["problems"])
    # A trade that moved serials moved exactly the quantity it recorded (historical simulated tape rows have no events and are not replayed).
    for r in conn.execute("""SELECT e.ref, SUM(e.quantity) AS moved, t.credit_amount AS traded
                             FROM Credit_Event e LEFT JOIN Credit_Transaction t ON ('trade:' || t.transaction_id) = e.ref
                             WHERE e.ref LIKE 'trade:%' GROUP BY e.ref, t.credit_amount"""):
        if r["traded"] is None or abs(r["moved"] - r["traded"]) > TOL:
            problems.append(f"{r['ref']}: serials moved {r['moved']} but the trade records {r['traded']}")
    return problems


def total_credits(conn):
    """Sum of all wallets. Trading must never change this (only emission adjustments do)."""
    return round(conn.execute("SELECT COALESCE(SUM(available_credit), 0) FROM Credit_Wallet").fetchone()[0], 6)
