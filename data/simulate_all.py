"""One database with everything: a simulated factory fleet AND a simulated carbon-credit market.
    python data/simulate_all.py --out cc_full.db --plants 120 --days 720 --force --admin-password "a-password-12+"
Plant data feeds Emissions, Operations, Intelligence, Twin, Causal, Neural and Risk; the 24 'Sim Trader' establishments and ~4,400 trades feed
Market AI, Trading, Ledger and auctions. The two worlds are separate on purpose (the traders are not the plants), so nothing in one
can distort the other. Synthetic data only."""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "data"))

import simulate_ops as SO  # noqa: E402
from app.db import connect  # noqa: E402
from app.market import populate as PM  # noqa: E402
from app.market import sim  # noqa: E402


def build(out, plants=120, months=48, days=720, seed=1, force=False, admin_password=None, demo=False):
    SO.build(out, plants=plants, months=months, seed=seed, force=force, admin_password=admin_password, demo=demo)
    conn = connect(out)
    try:
        s = PM.populate(conn, sim.make_market(days=days, seed=seed))
        conn.commit()
    finally:
        conn.close()
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "cc_full.db"))
    ap.add_argument("--plants", type=int, default=120)
    ap.add_argument("--months", type=int, default=48)
    ap.add_argument("--days", type=int, default=720)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--admin-password", default=None)
    ap.add_argument("--with-demo", action="store_true", help="also load the original demo data (ABC Steel Plant, demo wallets, listings, trades)")
    a = ap.parse_args()
    s = build(a.out, a.plants, a.months, a.days, a.seed, a.force, a.admin_password, a.with_demo)
    print(f"Created {a.out} (SYNTHETIC): {a.plants} plants x {a.months} months, plus {s['trades']} market trades {s['first_date']} -> {s['last_date']}")


if __name__ == "__main__":
    main()
