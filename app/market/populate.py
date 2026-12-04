"""Write a simulated market (market.sim) into the platform's tables so every page and API has data to work on.

Trades go into Credit_Transaction with historical timestamps and into the tamper-evident ledger, exactly like live trades. Wallets are set to opening + net flow, with the opening
balance just large enough that no agent is ever short (the simulator does not model inventory). Synthetic data only:
the establishments are named 'Sim Trader NN'. The planted-manipulation labels are NOT stored; they live only in the in-memory simulator.
"""
import datetime as dt

import numpy as np

from ..services import credits, ledger
from ..services.establishments import create_establishment

OPENING_BUFFER = 500.0


def populate(conn, market, today=None):
    """Caller commits. Returns dict(est_ids, first_date, last_date, trades)."""
    trades, daily = market["trades"], market["daily"]
    n_agents = market["truth"]["n_agents"]
    today = today or dt.date.today()
    shift = today - daily.date.iloc[-1]                                   # re-date the history to end today
    # Each agent starts with just enough credits that its balance never goes negative over the history, plus a buffer; the final wallet
    # is then opening + net flow, so wallets, trades and the ledger agree exactly.
    sgn = np.zeros((len(trades), n_agents))
    sgn[np.arange(len(trades)), trades.buyer.to_numpy()] += trades.qty.to_numpy()
    sgn[np.arange(len(trades)), trades.seller.to_numpy()] -= trades.qty.to_numpy()
    cum = np.cumsum(sgn, axis=0)
    opening = OPENING_BUFFER + np.maximum(0.0, -cum.min(axis=0))
    final = opening + cum[-1]
    est = []
    for i in range(n_agents):
        e = create_establishment(conn, f"Sim Trader {i + 1:02d}", "Trading Desk", "Simulated", 9000, today.year - 1)
        # The agent's closing balance is issued as a labelled 'simulated' batch of whole tonnes (never 'verified'). The trade tape below is a
        # recorded history of the simulation: it is NOT replayed as serial transfers, so the serials start from the closing balance.
        credits.issue_unverified(conn, e, max(1, int(np.ceil(float(final[i]) - 1e-9))), today.year, "simulated", "simulator", nested=True)
        est.append(e)
    for r in trades.itertuples():
        when = (r.date + shift).isoformat() + " 12:00:00"
        tid = conn.execute(
            """INSERT INTO Credit_Transaction (seller_est_id, buyer_est_id, credit_amount, price_per_credit, total_amount, status, created_at)
               VALUES (?,?,?,?,?, 'Completed', ?)""",
            (est[r.seller], est[r.buyer], round(r.qty, 6), round(r.price, 4), round(r.qty * r.price, 4), when)).lastrowid
        for who, delta, kind, verb in ((est[r.seller], -r.qty, "Credit Sale", "sold"), (est[r.buyer], r.qty, "Credit Purchase", "purchased")):
            conn.execute("INSERT INTO Credit_Ledger (est_id, change_amount, transaction_type, description, created_at) VALUES (?,?,?,?,?)",
                         (who, round(delta, 6), kind, f"Credits {verb} in transaction {tid}", when))
        ledger.append_trade(conn, tid)
    conn.execute("""INSERT INTO Market_History (trade_date, avg_price, credits_traded, trade_value, active_listings, credits_available)
                    SELECT DATE(created_at), AVG(price_per_credit), SUM(credit_amount), SUM(total_amount), 0, 0
                    FROM Credit_Transaction WHERE status = 'Completed' GROUP BY DATE(created_at)
                    ON CONFLICT (trade_date) DO UPDATE SET avg_price = excluded.avg_price, credits_traded = excluded.credits_traded,
                        trade_value = excluded.trade_value, active_listings = excluded.active_listings,
                        credits_available = excluded.credits_available""")
    return {"est_ids": est, "first_date": str(daily.date.iloc[0] + shift), "last_date": str(daily.date.iloc[-1] + shift), "trades": len(trades)}
