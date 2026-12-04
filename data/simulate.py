"""Generate SIMULATED history so the ML features have something to learn from.

    python3 data/simulate.py                       # writes cc_sim.db (your cc.db is never touched)
    python3 data/simulate.py --days 45 --seed 7 --out cc_sim.db --force
    CARBONX_DB=cc_sim.db python3 wsgi.py           # then browse the simulated market

What it does (all through the real engine, so every invariant holds):
  * builds a fresh demo database (data/seed.py),
  * adds ~18 months of monthly electricity activity for 6 establishments (rising / flat / falling
    trends) via normal INSERTs, so the existing triggers produce emission records and credits,
  * runs N trading days: agents post asks/bids around a mean-reverting "fair price" that also
    reacts to yesterday's order imbalance, cancel stale listings, and trade via the matching engine.
    Rows are back-dated so each simulated day lands on its own calendar date.

Everything here is synthetic. Credits are granted to the simulated agents (recorded in the ledger as
'Simulated credit grant'). Do not present forecasts made from this data as real-market results.
"""
import argparse
import os
import random
import sys
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import seed  # noqa: E402
from app.db import connect, ensure_wallet_system  # noqa: E402
from app.services import trading as T  # noqa: E402
from app.services import ledger  # noqa: E402
from app.services.integrity import check_invariants  # noqa: E402
from app.services.market import update_market_history  # noqa: E402

BASE_PRICE = 300.0
ELECTRICITY_SOURCE_ID = 3
STALE_AFTER_DAYS = 3
GRANT = 500
TREND_PROFILES = [          # (name, share of allowed limit emitted in month 1, monthly growth)
    ("rising", 1 / 40, 0.06),
    ("rising", 1 / 45, 0.05),
    ("flat", 1 / 30, 0.0),
    ("flat", 1 / 35, 0.0),
    ("falling", 1 / 20, -0.04),
    ("falling", 1 / 25, -0.03),
]
_PK = (("Credit_Transaction", "transaction_id"), ("Credit_Listing", "listing_id"),
       ("Credit_Bid", "bid_id"), ("Credit_Ledger", "ledger_id"))


def _utc_today():
    return datetime.now(timezone.utc).date()


def simulate_emissions(conn, rnd, months=18):
    """Monthly electricity activity for establishments that have none yet."""
    free = [r[0] for r in conn.execute(
        """SELECT e.est_id FROM Establishment e
           WHERE NOT EXISTS (SELECT 1 FROM Activity_Data a WHERE a.est_id = e.est_id)
           ORDER BY e.est_id""")]
    factor = conn.execute(
        "SELECT factor_value FROM Emission_Factor WHERE source_id = ? AND is_active = 1",
        (ELECTRICITY_SOURCE_ID,)).fetchone()[0]

    today = _utc_today()
    last_month = today.year * 12 + today.month - 2          # last full month
    chosen = []
    for est_id, (name, share, growth) in zip(free, TREND_PROFILES):
        allowed = conn.execute(
            "SELECT allowed_limit FROM Carbon_Report_View WHERE est_id = ?", (est_id,)).fetchone()[0]
        kg = allowed * share
        for m in range(months):
            t = last_month - (months - 1) + m
            period = f"{t // 12:04d}-{t % 12 + 1:02d}"
            noisy = kg * (1 + growth) ** m * rnd.uniform(0.92, 1.08)
            conn.execute(
                "INSERT INTO Activity_Data (est_id, source_id, quantity, period) VALUES (?, ?, ?, ?)",
                (est_id, ELECTRICITY_SOURCE_ID, round(noisy / factor, 2), period))
        chosen.append((est_id, name))
    conn.commit()
    return chosen


def _marks(conn):
    return {t: conn.execute(f"SELECT COALESCE(MAX({pk}), 0) FROM {t}").fetchone()[0] for t, pk in _PK}


def _backdate(conn, day, marks):
    stamp = f"{day.isoformat()} 12:00:00"
    for table, pk in _PK:
        conn.execute(f"UPDATE {table} SET created_at = ? WHERE {pk} > ?", (stamp, marks[table]))


def _grant_credits(conn, agents):
    """Funding is a labelled 'simulated' issuance through the credit lifecycle (never 'verified'): the wallet is only a projection of the
    serial-numbered holdings, so a raw balance edit would be reverted and flagged by credits.verify()."""
    from app.services import credits
    for est_id in agents:
        credits.issue_unverified(conn, est_id, GRANT, _utc_today().year, "simulated", "simulator")
    conn.commit()


def simulate_market(conn, rnd, days, agents):
    today = _utc_today()
    last_existing = conn.execute("SELECT MAX(DATE(created_at)) FROM Credit_Transaction").fetchone()[0]
    end = today - timedelta(days=1)
    start = end - timedelta(days=days - 1)
    if last_existing and start.isoformat() <= last_existing:
        max_days = (end - datetime.strptime(last_existing, "%Y-%m-%d").date()).days
        raise SystemExit(f"--days {days} would overlap existing demo trades; max is {max_days}.")

    _grant_credits(conn, agents)

    fair, imbalance = BASE_PRICE, 0.0
    listed_on = {}                                  # listing_id -> simulated day it was posted
    for d in range(days):
        day = start + timedelta(days=d)
        marks = _marks(conn)

        fair += 0.25 * (BASE_PRICE - fair) + fair * (0.03 * imbalance + rnd.gauss(0, 0.03))
        fair = max(fair, 20.0)

        for lid, posted in list(listed_on.items()):          # withdraw stale asks
            if (day - posted).days >= STALE_AFTER_DAYS:
                try:
                    T.cancel_listing(conn, lid, None, is_admin=True)
                except T.TradeError:
                    pass                                      # already sold
                del listed_on[lid]

        events = ["ask"] * rnd.randint(2, 4) + ["bid"] * rnd.randint(2, 5)
        rnd.shuffle(events)
        asks = bids = 0
        for ev in events:
            who = rnd.choice(agents)
            qty = rnd.randint(1, 6 if ev == "ask" else 5)          # whole tonnes: credits are serial-numbered units
            try:
                if ev == "ask":
                    price = round(fair * (1 + rnd.uniform(-0.03, 0.05)), 2)
                    r = T.create_listing(conn, who, qty, price)
                    listed_on[r["id"]] = day
                    asks += 1
                else:
                    price = round(fair * (1 + rnd.uniform(-0.05, 0.03)), 2)
                    T.place_bid(conn, who, qty, price)
                    bids += 1
            except T.TradeError:
                pass
        imbalance = (bids - asks) / max(bids + asks, 1)

        _backdate(conn, day, marks)
        update_market_history(conn, day.isoformat())
        conn.commit()

    # The engine refreshes history for the REAL today on each call; drop that row if no real trade exists.
    conn.execute("""DELETE FROM Market_History WHERE trade_date = DATE('now') AND NOT EXISTS
                    (SELECT 1 FROM Credit_Transaction WHERE DATE(created_at) = DATE('now'))""")
    conn.commit()
    return start, end


def run(out, days=45, seed_value=7, force=False, admin_password=None, plants=0):
    rnd = random.Random(seed_value)
    user, pw = seed.build(out, demo=True, force=force, admin_password=admin_password)

    conn = connect(out)
    try:
        ensure_wallet_system(conn)          # same normalisation the app does at startup
        conn.commit()
        trends = simulate_emissions(conn, rnd)
        agents = [r[0] for r in conn.execute("SELECT est_id FROM Credit_Wallet ORDER BY est_id LIMIT 8")]
        start, end = simulate_market(conn, rnd, days, agents)
        factory = None
        if plants:                                  # a synthetic factory population with ground truth (see simulate_ops.py)
            import numpy as np
            import simulate_ops
            factory = simulate_ops.populate(conn, np.random.default_rng(seed_value + 1), plants)
        from app.services import emission_calc
        emission_calc.mark_provenance(conn, [e for e, _ in trends] + list((factory or {}).get("est_ids", [])), "simulated")
        emission_calc.sync(conn)                    # lineage records for the legacy activities and any simulated months
        conn.commit()
        problems = check_invariants(conn)
        n_days = conn.execute("SELECT COUNT(*) FROM Market_History").fetchone()[0]
        n_tx = conn.execute("SELECT COUNT(*) FROM Credit_Transaction").fetchone()[0]
        chain = ledger.verify_chain(conn)
    finally:
        conn.close()
    return {"db": out, "admin": (user, pw), "start": start, "end": end, "trading_days": n_days,
            "transactions": n_tx, "emission_trends": trends, "invariant_problems": problems,
            "ledger": chain, "factory": factory}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "cc_sim.db"))
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--plants", type=int, default=0, help="also add N synthetic factories with 48 months of operations + ground truth")
    a = ap.parse_args()
    res = run(a.out, a.days, a.seed, a.force, plants=a.plants)
    print(f"Created {res['db']} (SIMULATED data)")
    print(f"  simulated window: {res['start']} -> {res['end']}   trading days in history: {res['trading_days']}")
    print(f"  transactions    : {res['transactions']}")
    print("  emission trends : " + ", ".join(f"est {e} {t}" for e, t in res["emission_trends"]))
    if res["factory"]:
        print(f"  factories       : {res['factory']['plants']} synthetic plants x {res['factory']['months']} months, {res['factory']['treated']} adopt renewables")
    user, pw = res["admin"]
    print(f"  admin user      : {user}" + (f"   password (shown once): {pw}" if pw else ""))
    if res["invariant_problems"]:
        print("  !! invariant problems:", res["invariant_problems"][:5])
        sys.exit(1)
    print(f"  books consistent: OK   ledger: {res['ledger']['blocks']} blocks, head {res['ledger']['head'][:16]}…")


if __name__ == "__main__":
    main()
