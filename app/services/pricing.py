"""Reference price for carbon credits - an ADVISORY, explainable number. It never forces a trade:
the order book (bids/asks) still decides what actually executes.

    reference = anchor x (1 + pressure_adjustment) x (1 + forecast_nudge)

anchor              Volume-weighted average price (VWAP) of the most recent trades. With no trades yet, the
                    midpoint of the best bid and best ask. With neither, there is no reference price.
pressure_adjustment Credits needed (projected shortfalls) vs credits listed for sale. Balanced -> 0.
                    Bounded to +/-10%:  MAX * (r^2 - 1) / (r^2 + 1)  with r = needed / listed.
                    Halved when no establishment has enough history to forecast (demand is then only
                    today's known deficits, a weaker signal).
forecast_nudge      Pulls toward the next-day price forecast, ONLY if that forecast beat its naive baseline
                    in backtesting (method == 'ridge'). 50% weight, bounded to +/-5%.
band                +/-1.28 standard deviations of recent trade prices (about an 80% range), or +/-5%
                    when there are fewer than 5 trades.

The weights and bounds are judgement calls, not fitted values: there is not enough history to calibrate
them. That is why every component is returned and shown to the user.
"""
import math
from datetime import datetime, timezone

from ..ml.data import load_market_history
from ..ml.forecast import forecast_price
from ..ml.outlook import market_outlook

RECENT_TRADES = 20
MAX_PRESSURE_ADJ = 0.10
MAX_FORECAST_NUDGE = 0.05
FORECAST_WEIGHT = 0.5
NO_FORECAST_SIGNAL_WEIGHT = 0.5
MIN_PRICE = 0.01
STALE_AFTER_DAYS = 30
BAND_Z = 1.28
DEFAULT_BAND = 0.05
MIN_BAND, MAX_BAND = 0.01, 0.25
MIN_TRADES_FOR_STDEV = 5


def pressure_adjustment(needed, listed, weight=1.0):
    """Bounded price pressure in [-MAX, +MAX] * weight. More demand per listed credit -> higher."""
    if needed <= 0 and listed <= 0:
        return 0.0
    if listed <= 0:
        raw = 1.0                                   # demand with nothing for sale
    elif needed <= 0:
        raw = -1.0                                  # supply with no demand
    else:
        r2 = (needed / listed) ** 2
        raw = (r2 - 1) / (r2 + 1)
    return weight * MAX_PRESSURE_ADJ * raw


def forecast_nudge(forecast, anchor):
    """Only a forecast that beat the naive baseline in backtesting is allowed to move the price."""
    if not forecast or not forecast.get("available") or forecast.get("method") != "ridge" or anchor <= 0:
        return 0.0
    pull = FORECAST_WEIGHT * (forecast["predicted_price"] / anchor - 1)
    return max(-MAX_FORECAST_NUDGE, min(MAX_FORECAST_NUDGE, pull))


def band_half_width(ref, prices):
    if len(prices) >= MIN_TRADES_FOR_STDEV:
        mean = sum(prices) / len(prices)
        sd = math.sqrt(sum((p - mean) ** 2 for p in prices) / (len(prices) - 1))
        rel = BAND_Z * sd / ref if ref > 0 else DEFAULT_BAND
    else:
        rel = DEFAULT_BAND
    return ref * max(MIN_BAND, min(MAX_BAND, rel))


def compute_reference(anchor, anchor_source, prices, needed, listed, forecastable, forecast,
                      n_trades=0, age_days=None):
    """Pure function: all inputs in, explained result out."""
    if anchor is None or not math.isfinite(anchor) or anchor <= 0:
        return {"available": False,
                "message": "No reference price yet: it needs at least one trade, or both a bid and an ask."}

    weight = 1.0 if forecastable > 0 else NO_FORECAST_SIGNAL_WEIGHT
    p_adj = pressure_adjustment(needed, listed, weight)
    f_nudge = forecast_nudge(forecast, anchor)
    ref = max(MIN_PRICE, anchor * (1 + p_adj) * (1 + f_nudge))
    half = band_half_width(ref, prices)

    stale = age_days is not None and age_days > STALE_AFTER_DAYS
    if anchor_source == "midpoint" or n_trades < 5:
        confidence = "low"
    else:
        confidence = "higher" if n_trades >= RECENT_TRADES else "medium"
    if stale and confidence != "low":
        confidence = "low"

    ratio = None if listed <= 0 else round(needed / listed, 2)
    notes = []
    if anchor_source == "midpoint":
        notes.append("No trades yet: anchored on the midpoint of the best bid and ask.")
    if stale:
        notes.append(f"The latest trade was {age_days} days ago; the market may have moved.")
    if forecastable == 0:
        notes.append("No establishment has enough history to forecast, so the demand signal counts half.")
    if forecast and forecast.get("available") and forecast.get("method") != "ridge":
        notes.append("The price forecast did not beat its naive baseline, so it does not influence this price.")
    if forecast and not forecast.get("available"):
        notes.append("Not enough trading history for a validated price forecast.")

    return {
        "available": True,
        "reference_price": round(ref, 2),
        "low": round(max(MIN_PRICE, ref - half), 2),
        "high": round(ref + half, 2),
        "anchor": round(anchor, 2),
        "anchor_source": anchor_source,
        "n_trades_used": n_trades,
        "age_days": age_days,
        "stale": stale,
        "confidence": confidence,
        "pressure": {"needed": round(needed, 2), "listed": round(listed, 2), "ratio": ratio,
                     "weight": weight, "adjustment_pct": round(p_adj * 100, 2)},
        "forecast": {"used": f_nudge != 0.0, "method": (forecast or {}).get("method"),
                     "nudge_pct": round(f_nudge * 100, 2)},
        "notes": notes,
    }


def reference_price(conn):
    """Gather the inputs from the database and compute the reference price."""
    trades = conn.execute(
        """SELECT price_per_credit AS p, credit_amount AS q, DATE(created_at) AS d
           FROM Credit_Transaction WHERE status = 'Completed'
           ORDER BY transaction_id DESC LIMIT ?""", (RECENT_TRADES,)).fetchall()

    anchor = source = None
    prices = [t["p"] for t in trades]
    age_days = None
    if trades:
        volume = sum(t["q"] for t in trades)
        anchor, source = sum(t["p"] * t["q"] for t in trades) / volume, "vwap"
        newest = max(t["d"] for t in trades)
        age_days = (datetime.now(timezone.utc).date() - datetime.strptime(newest, "%Y-%m-%d").date()).days
    else:
        bid = conn.execute("SELECT MAX(max_price) FROM Credit_Bid WHERE status='Open' AND remaining_credit > 0").fetchone()[0]
        ask = conn.execute("SELECT MIN(price_per_credit) FROM Credit_Listing WHERE status='Active' AND remaining_credit > 0").fetchone()[0]
        if bid is not None and ask is not None:
            anchor, source = (bid + ask) / 2, "midpoint"

    outlook = market_outlook(conn)
    forecast = forecast_price(load_market_history(conn))
    return compute_reference(
        anchor, source, prices, outlook["credits_needed_next"], outlook["credits_listed"],
        outlook["forecastable"], forecast, n_trades=len(trades), age_days=age_days)
