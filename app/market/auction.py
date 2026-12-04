"""Dutch (descending-price) auctions: the clock and the theory behind it.

A Dutch auction starts at a high price and lowers it until someone says "mine". For a seller who does not know what buyers are
willing to pay, the clock discovers it. The pure functions here are the clock itself; services/auction.py wires it to wallets
and the trade ledger. `simulate` checks the economics against theory:

  independent private values, n bidders, values uniform on [0, 1]
    second-price / English (truthful bidding)       E[revenue] = (n-1)/(n+1)
    first-price sealed bid, equilibrium bid (n-1)/n * v    the same (revenue equivalence)
    Dutch clock with equilibrium bidders             the same, because it is strategically identical to first-price
    Dutch clock with NAIVE bidders (accept at own value)    higher for the seller, zero surplus for the winner: they are being exploited
    coarse price steps                               lose revenue and sometimes allocate to the wrong bidder (ties inside one step)
"""
import math

import numpy as np


def price_at(start, reserve, duration_hours, elapsed_hours):
    """Linear clock from `start` down to `reserve` over `duration_hours`; the price never goes below the reserve."""
    if duration_hours <= 0:
        raise ValueError("duration must be positive")
    if start < reserve or reserve < 0 or start <= 0:
        raise ValueError("need start >= reserve >= 0 and start > 0")
    frac = min(1.0, max(0.0, elapsed_hours / duration_hours))
    return start - (start - reserve) * frac


def hours_until_price(start, reserve, duration_hours, target):
    """When (hours from the start) the clock reaches `target`; None if it never gets that low."""
    if target > start:
        return 0.0
    if target < reserve:
        return None
    if start == reserve:
        return 0.0
    return duration_hours * (start - target) / (start - reserve)


def equilibrium_bid(value, n):
    """Symmetric Bayes-Nash bid in a first-price / Dutch auction with n bidders and values uniform on [0, 1]."""
    return value * (n - 1) / n


def simulate(n, format, reserve=0.0, tick=0.0, n_sims=20000, seed=0):
    """Monte Carlo of one sale of one item. format: second_price | first_price | dutch | dutch_naive.
    -> dict(revenue, winner_surplus, efficiency (the highest-value bidder wins), sold)."""
    if n < 2:
        raise ValueError("need at least two bidders")
    rng = np.random.default_rng(seed)
    v = rng.uniform(0, 1, size=(n_sims, n))
    if format in ("second_price",):
        bids = v
    elif format in ("first_price", "dutch"):
        bids = v * (n - 1) / n
    elif format == "dutch_naive":
        bids = v
    else:
        raise ValueError(f"unknown format {format!r}")
    if tick > 0 and format.startswith("dutch"):
        bids = np.floor(bids / tick + 1e-12) * tick                     # a clock that moves in steps: you can only act on a grid price
    order = np.argsort(-bids, axis=1, kind="stable")
    top = bids[np.arange(n_sims), order[:, 0]]
    second = bids[np.arange(n_sims), order[:, 1]]
    # ties inside one price step are broken at random
    tied = np.isclose(bids, top[:, None]).sum(axis=1)
    winner = order[:, 0].copy()
    for i in np.where(tied > 1)[0]:
        winner[i] = rng.choice(np.where(np.isclose(bids[i], top[i]))[0])
    sold = top >= reserve - 1e-12
    pay = second if format == "second_price" else top
    pay = np.maximum(pay, reserve) if format == "second_price" else pay
    rev = np.where(sold, pay, 0.0)
    surplus = np.where(sold, v[np.arange(n_sims), winner] - pay, 0.0)
    best = v.argmax(axis=1)
    return {"revenue": float(rev.mean()), "winner_surplus": float(surplus.mean()), "efficiency": float((winner == best)[sold].mean()),
            "sold": float(sold.mean()), "se_revenue": float(rev.std(ddof=1) / math.sqrt(n_sims))}


def theory_revenue(n):
    """Expected revenue with no reserve under revenue equivalence."""
    return (n - 1) / (n + 1)
