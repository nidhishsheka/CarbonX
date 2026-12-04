"""Trading recommendations as a decision under uncertainty, graded by what they would actually have cost.

The question: "I need N credits by a deadline H days away (or I hold N I can sell by then). Buy/sell now, in instalments, or wait?"
Method:
  1. Forecast the price path: expected cumulative return and out-of-sample spread at several horizons (price.horizon_outlook).
  2. Simulate many price paths consistent with that forecast.
  3. Cost each policy on every path (buy-now, 4 instalments, buy-at-deadline) and pick the one with the lowest
         expected cost + risk_aversion * (CVaR95 - expected cost)
     so a risk-averse buyer pays something for a narrower bad tail.
  4. Return the action with its expected saving versus the alternatives and an honest uncertainty statement.
The recommendation is advice computed from a model, not a prediction of the future; it never places an order.
Graded in backtest() on the simulator: realised cost per credit of the model's choice vs always-now, always-deadline and always-instalments,
using only information available at each decision date.
"""
import numpy as np

from . import price as P

POLICIES = ("buy_now", "instalments", "wait")
SELL_NAMES = {"buy_now": "sell_now", "instalments": "sell_in_instalments", "wait": "hold_to_deadline"}
INSTALMENTS = 4
CVAR_Q = 0.95
SLIPPAGE = 0.0


def _interp(hs, ys, x):
    return float(np.interp(x, [0.0] + list(hs), [0.0] + list(ys)))


def simulate_paths(logp0, outlook, days, n=2000, seed=0):
    """Log-price paths (n x days+1) with the forecast drift curve and spread curve. Increments are Gaussian with variance matched to the
    out-of-sample spread at each horizon (never allowed to shrink)."""
    rng = np.random.default_rng(seed)
    hs, mean, sd = outlook["horizons"], outlook["mean"], outlook["sd"]
    t = np.arange(days + 1)
    drift = np.array([_interp(hs, mean, x) for x in t])
    s = np.array([_interp(hs, sd, x) for x in t])
    s = np.maximum.accumulate(s)
    var_inc = np.diff(s ** 2, prepend=0.0)
    var_inc[0] = 0.0
    noise = np.cumsum(rng.normal(size=(n, days + 1)) * np.sqrt(np.maximum(var_inc, 0.0)), axis=1)
    return logp0 + drift + noise


def policy_costs(paths, quantity, side="buy"):
    """Per-path cost (buy) or proceeds (sell) of each policy. Prices on the path are per credit; days index columns, deadline = last."""
    price = np.exp(paths)
    days = paths.shape[1] - 1
    now = price[:, 0] * quantity * (1 + SLIPPAGE if side == "buy" else 1 - SLIPPAGE)
    marks = np.unique(np.linspace(0, days, INSTALMENTS).round().astype(int))
    inst = price[:, marks].mean(axis=1) * quantity
    wait = price[:, days] * quantity
    return {"buy_now": now, "instalments": inst, "wait": wait}


def _cvar(x, q, side):
    tail = np.quantile(x, q) if side == "buy" else np.quantile(x, 1 - q)
    sel = x[x >= tail] if side == "buy" else x[x <= tail]
    return float(sel.mean())


def choose(costs, risk_aversion=0.5, side="buy"):
    """-> (policy, table). Buyers minimise cost + lambda*(CVaR - mean); sellers maximise proceeds - lambda*(mean - lower-tail mean)."""
    table = {}
    for name, c in costs.items():
        mean = float(c.mean())
        cv = _cvar(c, CVAR_Q, side)
        penalty = (cv - mean) if side == "buy" else (mean - cv)
        table[name] = {"expected": mean, "cvar95": cv, "sd": float(c.std()), "objective": mean + risk_aversion * penalty if side == "buy" else mean - risk_aversion * penalty}
    best = (min if side == "buy" else max)(table, key=lambda k: table[k]["objective"])
    return best, table


def recommend(daily, quantity, days_to_deadline, side="buy", risk_aversion=0.25, seed=0, price_col="vwap", qty_col="qty"):
    """Full recommendation dict, or an 'unavailable' dict explaining why not."""
    if quantity <= 0 or days_to_deadline < 1:
        raise ValueError("quantity must be positive and the deadline at least one day away")
    if side not in ("buy", "sell"):
        raise ValueError("side must be 'buy' or 'sell'")
    try:
        frame = P.build_frame(daily, price_col, qty_col)
        outlook = P.horizon_outlook(frame, horizons=tuple(sorted({1, 5, 10, 20, 30, int(days_to_deadline)})))
    except ValueError as e:
        return {"available": False, "message": str(e)}
    last = frame[frame.ready].iloc[-1]
    paths = simulate_paths(float(last.logp), outlook, int(days_to_deadline), seed=seed)
    costs = policy_costs(paths, quantity, side)
    best, table = choose(costs, risk_aversion, side)
    names = POLICIES if side == "buy" else tuple(SELL_NAMES[p] for p in POLICIES)
    sign = 1 if side == "buy" else -1
    alt = {k: sign * (table[k]["expected"] - table[best]["expected"]) for k in table if k != best}
    price0 = float(np.exp(last.logp))
    action = best if side == "buy" else SELL_NAMES[best]
    used = any(outlook["used_model"])
    return {"available": True, "side": side, "action": action, "quantity": float(quantity), "days_to_deadline": int(days_to_deadline),
            "current_price": price0, "table": {(k if side == "buy" else SELL_NAMES[k]): v for k, v in table.items()},
            "expected_saving_vs": {(k if side == "buy" else SELL_NAMES[k]): float(v) for k, v in alt.items()},
            "outlook": outlook, "model_used": used, "risk_aversion": risk_aversion,
            "caveat": ("The forecast beat a random walk in out-of-sample tests, but prices are noisy: the expected saving can be negative on any one path."
                       if used else "No horizon beat a random walk, so the model claims no drift; the choice rests on risk preference only.")}


def backtest(daily, quantity=100.0, deadline=30, step=15, start=300, risk_aversion=0.25, seed=0):
    """Re-run the recommendation at past dates using only data before them; cost it on what the price then actually did.
    -> dict(policies -> mean/sd cost per credit relative to 'wait', n, model_choice_counts, hindsight)."""
    d = daily.reset_index(drop=True)
    px = d["vwap"].ffill().to_numpy()
    rows = []
    for t0 in range(start, len(d) - deadline - 1, step):
        hist = d.iloc[:t0 + 1]
        rec = recommend(hist, quantity, deadline, "buy", risk_aversion, seed)
        if not rec["available"]:
            continue
        fut = px[t0:t0 + deadline + 1]
        marks = np.unique(np.linspace(0, deadline, INSTALMENTS).round().astype(int))
        cost = {"buy_now": fut[0], "instalments": fut[marks].mean(), "wait": fut[-1]}
        rows.append({"t0": t0, "choice": rec["action"], "price0": rec["current_price"], **{k: v for k, v in cost.items()}, "model": cost[rec["action"]]})
    if not rows:
        raise ValueError("not enough history to backtest")
    r = rows
    arr = {k: np.array([x[k] for x in r]) for k in ("buy_now", "instalments", "wait", "model")}
    hind = np.minimum.reduce([arr["buy_now"], arr["instalments"], arr["wait"]])
    ref = arr["wait"]
    summary = {k: {"mean_cost_per_credit": float(v.mean()), "sd": float(v.std()), "vs_wait_pct": float(100 * (v - ref).mean() / ref.mean())}
               for k, v in arr.items()}
    summary["hindsight_best"] = {"mean_cost_per_credit": float(hind.mean()), "sd": float(hind.std()), "vs_wait_pct": float(100 * (hind - ref).mean() / ref.mean())}
    choice = {}
    for x in r:
        choice[x["choice"]] = choice.get(x["choice"], 0) + 1
    return {"n": len(r), "summary": summary, "choices": choice, "decisions": [{"t0": x["t0"], "choice": x["choice"], "price0": x["price0"]} for x in r], "quantity": quantity, "deadline_days": deadline,
            "paired_diff_model_vs_now": float((arr["model"] - arr["buy_now"]).mean()), "paired_se": float((arr["model"] - arr["buy_now"]).std(ddof=1) / np.sqrt(len(r)))}
