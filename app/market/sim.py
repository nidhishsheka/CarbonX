"""An agent-based carbon-credit market with planted ground truth.

Real markets never tell you the true fair value, the true demand elasticity, or which trades were manipulation. This simulator does,
so every model in the market phase can be graded the way the causal and factory phases were. Everything is synthetic.

World (per day t):
  fair value    log F_t mean-reverts to a seasonal level that rises into quarterly compliance deadlines, with a volatility REGIME
                (calm / turbulent, a two-state Markov chain) and a supply shock s_t (extra credits on offer) that pushes the traded price down by 1.2 s_t
  demand        Q_t = exp(a - e * log P_t + b * d_t + eta_t) credits; e is the TRUE price elasticity. Price responds to the demand
                shock eta_t (phi * eta_t), so price is ENDOGENOUS: OLS of quantity on price is biased. The supply shock s_t moves
                price but is unrelated to demand, which makes it a valid instrument for two-stage least squares.
  trades        a Poisson number of trades per day between random agents at P_t with small noise; quantities split Q_t
  manipulation  planted and labelled:  wash       a round trip A->B, B->A within 2 days, similar size and price
                                        spike      a single off-market print 25-60% away from fair value
                                        burst      one agent fires 10-20 tiny trades in one day
"""
import datetime as dt

import numpy as np
import pandas as pd

ELASTICITY = 1.2                 # true: demand falls 1.2% for each 1% price rise
DEADLINE_PERIOD = 90             # compliance deadline every ~quarter
KINDS = ("wash", "spike", "burst")


def make_market(days=720, n_agents=24, seed=0, start=dt.date(2024, 1, 1), anomaly_rate=0.04, elasticity=ELASTICITY, mean_trades=6.0):
    """-> dict(trades=DataFrame, daily=DataFrame, truth=dict). Deterministic for a seed."""
    rng = np.random.default_rng(seed)
    t = np.arange(days)
    phase = (t % DEADLINE_PERIOD) / DEADLINE_PERIOD
    seasonal = 0.06 * np.sin(2 * np.pi * (phase - 0.25)) + 0.04 * (phase > 0.85)           # price pressure builds toward each deadline
    regime = np.zeros(days, dtype=int)
    for i in range(1, days):
        regime[i] = (1 - regime[i - 1]) if rng.uniform() < (0.03 if regime[i - 1] == 0 else 0.08) else regime[i - 1]
    sigma = np.where(regime == 1, 0.07, 0.02)
    supply = np.zeros(days)
    demand_shifter = np.zeros(days)
    eta = rng.normal(0, 0.15, days)
    for i in range(1, days):
        supply[i] = 0.7 * supply[i - 1] + rng.normal(0, 0.03)
        demand_shifter[i] = 0.5 * demand_shifter[i - 1] + rng.normal(0, 1.0)
    log_fair = np.zeros(days)
    log_fair[0] = np.log(40.0)
    base = np.log(40.0)
    for i in range(1, days):
        target = base + seasonal[i]
        log_fair[i] = log_fair[i - 1] + 0.10 * (target - log_fair[i - 1]) + sigma[i] * rng.normal()
    phi = 0.25
    log_price = log_fair + phi * eta - 1.2 * supply                                                # observed day price level (fair value plus a demand-shock premium)
    price = np.exp(log_price)
    a, b = 9.5, 0.25
    qty_total = np.exp(a - elasticity * log_price + b * demand_shifter + eta)

    rows, tid = [], 0

    def add(day, seller, buyer, qty, p, kind=None):
        nonlocal tid
        tid += 1
        rows.append(dict(trade_id=tid, day=int(day), seller=int(seller), buyer=int(buyer), qty=float(qty), price=float(p), kind=kind))

    for d in range(days):
        n = max(1, rng.poisson(mean_trades))
        w = rng.dirichlet(np.ones(n) * 2.0)
        for k in range(n):
            s, b_ = rng.choice(n_agents, 2, replace=False)
            add(d, s, b_, max(1.0, qty_total[d] * w[k]), price[d] * np.exp(rng.normal(0, 0.006)))
    n_events = int(anomaly_rate * len(rows) / 2.85)                                    # ~2.85 planted trades per event on average
    for _ in range(n_events):
        kind = KINDS[int(rng.choice(3, p=[0.45, 0.45, 0.10]))]
        d = int(rng.integers(5, days - 5))
        if kind == "wash":
            a_, b_ = rng.choice(n_agents, 2, replace=False)
            q = float(np.exp(rng.normal(np.log(max(qty_total[d], 10) / 5), 0.3)))
            add(d, a_, b_, q, price[d] * np.exp(rng.normal(0, 0.004)), "wash")
            d2 = d + int(rng.integers(0, 3))
            add(d2, b_, a_, q * rng.uniform(0.9, 1.1), price[d2] * np.exp(rng.normal(0, 0.004)), "wash")
        elif kind == "spike":
            s, b_ = rng.choice(n_agents, 2, replace=False)
            sign = rng.choice([-1, 1])
            add(d, s, b_, float(np.exp(rng.normal(np.log(max(qty_total[d], 10) / 6), 0.4))), price[d] * (1 + sign * rng.uniform(0.25, 0.6)), "spike")
        else:
            a_ = int(rng.integers(n_agents))
            for _ in range(int(rng.integers(10, 21))):
                other = int(rng.choice([x for x in range(n_agents) if x != a_]))
                s, b_ = (a_, other) if rng.uniform() < 0.5 else (other, a_)
                add(d, s, b_, float(rng.uniform(1, 8)), price[d] * np.exp(rng.normal(0, 0.006)), "burst")
    trades = pd.DataFrame(rows).sort_values(["day", "trade_id"]).reset_index(drop=True)
    trades["trade_id"] = np.arange(1, len(trades) + 1)
    trades["label"] = trades.kind.notna().astype(int)
    trades["date"] = [start + dt.timedelta(days=int(x)) for x in trades.day]
    clean = trades[trades.label == 0]
    g = clean.groupby("day")
    vwap = (clean.price * clean.qty).groupby(clean.day).sum() / g.qty.sum()
    daily = pd.DataFrame({"day": t, "date": [start + dt.timedelta(days=int(x)) for x in t], "fair": np.exp(log_fair), "price_level": price,
                          "regime": regime, "supply_shock": supply, "demand_shifter": demand_shifter, "demand_noise": eta, "true_qty": qty_total})
    daily["vwap"] = vwap.reindex(daily.day).to_numpy()
    daily["qty"] = g.qty.sum().reindex(daily.day).to_numpy()
    daily["n_trades"] = g.size().reindex(daily.day).fillna(0).to_numpy()
    return {"trades": trades, "daily": daily, "truth": {"elasticity": elasticity, "phi": phi, "a": a, "b": b, "n_agents": n_agents}}
