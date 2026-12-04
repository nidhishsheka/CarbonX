"""Build a database with a simulated carbon-credit market: python data/simulate_market.py --out cc_market.db --days 720 --force

Synthetic. 24 'Sim Trader' establishments, ~4,400 trades over `--days` days with a regime-switching price, a deadline cycle, a true demand
elasticity, and planted manipulation (wash trades, off-market prints, bursts). The planted truth stays in the simulator; models are graded
against it by app/services/market_ai.lab()."""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "data"))

from app.db import connect  # noqa: E402
from app.market import populate as PM  # noqa: E402
from app.market import sim  # noqa: E402


def build(out, days=720, seed=0, force=False, admin_password=None):
    import seed as seed_module
    seed_module.build(out, demo=False, force=force, admin_password=admin_password)
    conn = connect(out)
    try:
        s = PM.populate(conn, sim.make_market(days=days, seed=seed))
        conn.commit()
    finally:
        conn.close()
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "cc_market.db"))
    ap.add_argument("--days", type=int, default=720)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    s = build(a.out, a.days, a.seed, a.force)
    print(f"Created {a.out} (SYNTHETIC market): {s['trades']} trades, {s['first_date']} -> {s['last_date']}")


if __name__ == "__main__":
    main()
