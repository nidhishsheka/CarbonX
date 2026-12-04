"""Portfolio accounting for one establishment's carbon credits: FIFO cost basis, realised and unrealised P&L, risk.

Conventions (all stated because P&L is an accounting choice, not a fact of nature):
  * Inventory is consumed first-in-first-out: a sale is matched against the oldest lots.
  * Credits held before the first recorded trade (allocations) form an OPENING lot with a stated cost basis (default 0: free allowance).
  * Selling more than the known inventory leaves an unmatched (short) quantity; it is reported, never silently dropped.
  * Unrealised P&L marks remaining lots at a given price (the latest trade or reference price).
Risk: one-day historical-simulation Value-at-Risk and Expected Shortfall on the position's value from the market's own return history, and a
filtered version that rescales each historical return by the ratio of current to then-prevailing EWMA volatility.
"""
import math

import numpy as np


def fifo(events, opening_qty=0.0, opening_cost=0.0):
    """events: iterable of dict(trade_id, day, side ('buy'|'sell'), qty, price) in time order.
    -> dict(realized, sales [...], lots [(qty, unit_cost)], position, avg_cost, short_qty, bought, sold, fees 0)."""
    lots = []
    if opening_qty > 0:
        lots.append([float(opening_qty), float(opening_cost), "opening"])
    realized, sales, short = 0.0, [], 0.0
    bought = sold = 0.0
    for e in events:
        q, p = float(e["qty"]), float(e["price"])
        if q <= 0 or p < 0 or not math.isfinite(q) or not math.isfinite(p):
            raise ValueError(f"invalid trade {e!r}")
        if e["side"] == "buy":
            lots.append([q, p, e.get("trade_id")])
            bought += q
        elif e["side"] == "sell":
            sold += q
            need, cost = q, 0.0
            while need > 1e-12 and lots:
                take = min(need, lots[0][0])
                cost += take * lots[0][1]
                lots[0][0] -= take
                need -= take
                if lots[0][0] <= 1e-12:
                    lots.pop(0)
            matched = q - need
            short += need
            proceeds = matched * p
            pnl = proceeds - cost
            realized += pnl
            sales.append({"trade_id": e.get("trade_id"), "day": e.get("day"), "qty": q, "matched": matched, "unmatched": need,
                          "proceeds": proceeds, "cost": cost, "pnl": pnl})
        else:
            raise ValueError(f"side must be 'buy' or 'sell', got {e['side']!r}")
    position = sum(l[0] for l in lots)
    cost_basis = sum(l[0] * l[1] for l in lots)
    return {"realized": realized, "sales": sales, "lots": [(l[0], l[1]) for l in lots], "position": position,
            "avg_cost": cost_basis / position if position > 1e-12 else 0.0, "cost_basis": cost_basis, "short_qty": short,
            "bought": bought, "sold": sold}


def unrealized(lots, mark_price):
    return float(sum(q * (mark_price - c) for q, c in lots))


def summary(events, mark_price, opening_qty=0.0, opening_cost=0.0):
    f = fifo(events, opening_qty, opening_cost)
    u = unrealized(f["lots"], mark_price)
    f.update(unrealized=u, total_pnl=f["realized"] + u, mark_price=float(mark_price), market_value=f["position"] * float(mark_price))
    return f


def pnl_curve(events, price_by_day, opening_qty=0.0, opening_cost=0.0):
    """Daily total P&L (realised + unrealised at that day's price). price_by_day: dict day -> price. Events are applied up to each day."""
    out = []
    ev = sorted(events, key=lambda e: (e["day"], e.get("trade_id", 0)))
    i = 0
    applied = []
    for d in sorted(price_by_day):
        while i < len(ev) and ev[i]["day"] <= d:
            applied.append(ev[i])
            i += 1
        s = summary(applied, price_by_day[d], opening_qty, opening_cost)
        out.append({"day": d, "realized": s["realized"], "unrealized": s["unrealized"], "total": s["total_pnl"], "position": s["position"]})
    return out


def var_es(position, price, log_returns, conf=0.95, vol_scale=None):
    """One-day historical-simulation VaR and ES of a long position (loss reported as a POSITIVE amount; 0 if the position is flat/short-free).
    vol_scale: optional per-return multipliers (current vol / vol then) for filtered historical simulation."""
    r = np.asarray(log_returns, float)
    if len(r) < 30:
        raise ValueError("need at least 30 returns for a historical VaR")
    if vol_scale is not None:
        r = r * np.asarray(vol_scale, float)
    pnl = position * price * (np.exp(r) - 1.0)
    q = np.quantile(pnl, 1 - conf)
    tail = pnl[pnl <= q]
    return {"var": float(max(0.0, -q)), "es": float(max(0.0, -tail.mean())), "conf": conf, "n": int(len(r))}
