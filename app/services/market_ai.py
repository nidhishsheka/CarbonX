"""Market intelligence: forecasts, volatility regimes, demand elasticity, anomaly screening, an execution recommendation and a
portfolio view, all computed from the platform's own completed trades. `lab()` grades the same methods on a simulated market whose
truth is known, because on real data there is no answer key.

Honesty rules baked in: a forecast that does not beat a random walk out of sample claims no drift; an OLS elasticity is labelled as
likely biased (price and quantity are set together); an anomaly is a reason to look, never a verdict.
"""
import datetime as dt
import threading

import numpy as np
import pandas as pd

from ..market import anomaly as AN
from ..market import auction as AU
from ..market import portfolio as PF
from ..market import price as P
from ..market import recommend as RC
from ..market import sim
from .jsonutil import clean

MIN_DAYS = 120
MAX_TAPE = 5000
_LAB = {}
_LAB_LOCK = threading.Lock()


def load_tape(conn, limit=MAX_TAPE):
    """Most recent `limit` completed trades -> DataFrame(trade_id, day, seller, buyer, qty, price, date). `day` counts from the first date."""
    rows = conn.execute(
        """SELECT transaction_id, seller_est_id, buyer_est_id, credit_amount, price_per_credit, DATE(created_at)
           FROM Credit_Transaction WHERE status = 'Completed' ORDER BY created_at DESC, transaction_id DESC LIMIT ?""", (int(limit),)).fetchall()
    if not rows:
        return pd.DataFrame(columns=["trade_id", "day", "seller", "buyer", "qty", "price", "date"])
    t = pd.DataFrame([tuple(r) for r in rows], columns=["trade_id", "seller", "buyer", "qty", "price", "date"])
    t["date"] = pd.to_datetime(t["date"]).dt.date
    t = t.sort_values(["date", "trade_id"]).reset_index(drop=True)
    t["day"] = [(d - t["date"].iloc[0]).days for d in t["date"]]
    return t[["trade_id", "day", "seller", "buyer", "qty", "price", "date"]]


def daily_from_tape(tape):
    """One row per calendar day (days without trades kept, vwap NaN)."""
    if tape.empty:
        return pd.DataFrame(columns=["day", "date", "vwap", "qty", "n_trades"])
    g = tape.assign(v=tape.qty * tape.price).groupby("day").agg(v=("v", "sum"), qty=("qty", "sum"), n_trades=("qty", "size"))
    g = g.reindex(range(int(tape.day.min()), int(tape.day.max()) + 1))
    g["vwap"] = g.v / g.qty
    g["qty"] = g.qty.fillna(0.0)
    g["n_trades"] = g.n_trades.fillna(0).astype(int)
    g.index.name = "day"
    g = g.reset_index()
    first = tape.date.iloc[0]
    g["date"] = [first + dt.timedelta(days=int(d) - int(tape.day.min())) for d in g.day]
    return g[["day", "date", "vwap", "qty", "n_trades"]]


def _ok(daily):
    return len(daily) >= MIN_DAYS and daily.vwap.notna().sum() >= MIN_DAYS // 2


def _unavailable(daily):
    return {"available": False, "message": f"Need at least {MIN_DAYS} days of trades; have {len(daily)}."}


def regimes(daily):
    f = P.build_frame(daily)
    reg = P.classify_regimes(f.vol_ewma.to_numpy())
    return {"current": int(reg[-1]), "share_high": float(reg.mean()), "daily_vol": float(f.vol_ewma.iloc[-1]),
            "days": [{"day": int(d), "price": float(np.exp(p)), "regime": int(r)} for d, p, r in zip(f.day, f.logp, reg)][-240:]}


def demand(daily):
    """OLS elasticity from observed data. Without an instrument this is NOT causal, and says so."""
    d = daily[(daily.qty > 0) & daily.vwap.notna()]
    if len(d) < 60:
        return {"available": False, "message": "Too few trading days."}
    ctrl = np.column_stack([np.sin(2 * np.pi * d.day / P.DEADLINE_PERIOD), np.cos(2 * np.pi * d.day / P.DEADLINE_PERIOD)])
    e = P.elasticity(np.log(d.qty.to_numpy()), np.log(d.vwap.to_numpy()), ctrl)
    return {"available": True, **e, "likely_biased": True,
            "caveat": ("Price and quantity are determined together, so an OLS slope mixes the demand curve with supply movements and is "
                       "typically biased towards zero. A causal estimate needs a supply-side instrument; see the lab for how large the bias can be.")}


def anomalies(tape, top=15, seed=0):
    if len(tape) < 200:
        return {"available": False, "message": "Need at least 200 trades for screening."}
    sc = AN.score_trades(tape, seed=seed)
    t = tape.sort_values(["day", "trade_id"]).reset_index(drop=True)
    sc = sc.reset_index(drop=True)
    order = np.argsort(-sc.ensemble.to_numpy(), kind="stable")[:top]
    items = [{"trade_id": int(t.trade_id[i]), "date": str(t.date[i]), "seller": int(t.seller[i]), "buyer": int(t.buyer[i]),
              "qty": float(t.qty[i]), "price": float(t.price[i]), "score": float(sc.ensemble[i]), "why": sc.why[i] or "unusual overall"} for i in order]
    return {"available": True, "n_trades": int(len(t)), "items": items,
            "note": "An anomaly is an investigation signal, not proof of wrongdoing: each item has an ordinary explanation to rule out first."}


def portfolio(conn, est_id, tape, daily):
    if est_id is None or tape.empty:
        return {"available": False}
    ev = []
    for r in tape.itertuples():
        if r.buyer == est_id:
            ev.append({"trade_id": int(r.trade_id), "day": int(r.day), "side": "buy", "qty": r.qty, "price": r.price})
        if r.seller == est_id:
            ev.append({"trade_id": int(r.trade_id), "day": int(r.day), "side": "sell", "qty": r.qty, "price": r.price})
    w = conn.execute("SELECT available_credit FROM Credit_Wallet WHERE est_id = ?", (est_id,)).fetchone()
    wallet = float(w[0]) if w else 0.0
    bought = sum(e["qty"] for e in ev if e["side"] == "buy")
    sold = sum(e["qty"] for e in ev if e["side"] == "sell")
    opening = max(0.0, wallet - (bought - sold))
    prices = daily.vwap.ffill()
    mark = float(prices.iloc[-1])
    s = PF.summary(ev, mark, opening, mark if opening else 0.0)
    out = {"available": True, "events": len(ev), "opening_qty": opening, "mark_price": mark, "position": s["position"],
           "avg_cost": s["avg_cost"], "realized": s["realized"], "unrealized": s["unrealized"], "total_pnl": s["total_pnl"],
           "short_qty": s["short_qty"],
           "note": "Credits held before the first recorded trade are costed at today's price, so they add no unrealised P&L."}
    r = np.diff(np.log(prices.to_numpy()))
    if len(r) >= 30 and s["position"] > 0:
        f = P.build_frame(daily)
        scale = (f.vol_ewma.iloc[-1] / f.vol_ewma.replace(0, np.nan)).to_numpy()[1:]
        scale = np.nan_to_num(scale, nan=1.0, posinf=1.0)
        out["risk"] = PF.var_es(s["position"], mark, r, 0.95, scale)
    return out


def overview(conn, est_id=None, quantity=100.0, days=30, risk=0.25, side="buy", seed=0):
    tape = load_tape(conn)
    daily = daily_from_tape(tape)
    if not _ok(daily):
        return _unavailable(daily)
    out = {"available": True, "n_trades": int(len(tape)), "days": int(len(daily)), "last_date": str(daily.date.iloc[-1])}
    out["forecast"] = P.forecast(daily)
    out["regimes"] = regimes(daily)
    out["demand"] = demand(daily)
    out["anomalies"] = anomalies(tape, seed=seed)
    out["recommendation"] = RC.recommend(daily, quantity, days, side, risk, seed)
    out["portfolio"] = portfolio(conn, est_id, tape, daily)
    out["price_history"] = [{"day": int(d), "price": None if pd.isna(p) else float(p)} for d, p in zip(daily.day, daily.vwap)][-240:]
    return clean(out)


# --------------------------------------------------------------------------------------------------------------- lab
def lab(seed=0, days=720, refresh=False):
    """Grade every method against a simulated market with planted truth. Cached in-process per (seed, days)."""
    key = (seed, days)
    with _LAB_LOCK:
        if key in _LAB and not refresh:
            return _LAB[key]
    m = sim.make_market(days=days, seed=seed)
    d, tr, truth = m["daily"], m["trades"], m["truth"]
    f = P.build_frame(d)
    bt = P.walk_forward(f, last=240)
    lq, lp = np.log(d.true_qty.to_numpy()), np.log(d.price_level.to_numpy())
    ols = P.elasticity(lq, lp, d.demand_shifter.to_numpy())
    iv = P.elasticity(lq, lp, d.demand_shifter.to_numpy(), d.supply_shock.to_numpy())
    reg = P.classify_regimes(f.vol_ewma.to_numpy())
    agree = float((reg == d.regime.to_numpy()).mean())
    base = float(max(d.regime.mean(), 1 - d.regime.mean()))
    bts = {str(lam): RC.backtest(d, risk_aversion=lam, seed=seed) for lam in (0.0, 0.25, 0.5)}
    auctions = {fmt: AU.simulate(5, fmt, seed=seed) for fmt in ("second_price", "first_price", "dutch", "dutch_naive")}
    out = clean({
        "seed": seed, "days": days, "n_trades": int(len(tr)), "truth": {"elasticity": -truth["elasticity"]},
        "forecast": P.score(bt), "elasticity": {"ols": ols, "2sls": iv, "true": -truth["elasticity"]},
        "regime": {"agreement": agree, "base_rate": base}, "anomaly": AN.grade(tr, AN.score_trades(tr, seed=seed)),
        "recommendation": bts, "auction": auctions, "auction_theory_revenue": AU.theory_revenue(5)})
    with _LAB_LOCK:
        _LAB[key] = out
    return out
