"""Rule-based anomaly detection over emissions and trades. Stateless: computed on demand.

Why robust statistics instead of Isolation Forest / DBSCAN: each establishment has a handful of periods and
the market a few hundred trades. At that size a fitted model has nothing to learn from, but a median/MAD test
is well understood, needs no training, and can say exactly *why* something was flagged. Every alert carries
its evidence so a human can judge it. Alerts are leads to review, not findings of wrongdoing.

Detectors
  emission_outlier    A period's emissions are far from the establishment's own robust trend.
  price_outlier       A trade price is far from the median of the preceding trades.
  round_trip          A -> B then B -> A for a similar quantity within a few days (wash-trading pattern).
  burst               One establishment is party to many trades in a single day.
  concentration       Most of an establishment's trades are with one counterparty.
"""
import numpy as np
from scipy import stats

from ..ml.emissions import parse_period, period_label

SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}

# ---- emission outliers
MIN_PERIODS = 6
Z_EMISSION = 3.5
Z_EMISSION_HIGH = 6.0
LEVEL_FLOOR = 0.02            # deviations under 2% of the typical level are never "anomalies"

# ---- trade rules
PRICE_WINDOW = 20
PRICE_MIN_HISTORY = 8
PRICE_Z = 4.0
PRICE_MIN_REL_DEV = 0.15      # and at least 15% away from the median
PRICE_HIGH_REL_DEV = 0.50
WASH_WINDOW_DAYS = 3
WASH_QTY_TOLERANCE = 0.20
ROUND_TRIPS_MEDIUM, ROUND_TRIPS_HIGH = 2, 4    # one round trip is weak evidence: on a random 8-agent market it happens by chance
BURST_MEDIUM, BURST_HIGH = 8, 15
CONCENTRATION_MIN_TRADES = 6
CONCENTRATION_SHARE = 0.80


def _alert(kind, severity, message, est_ids, **evidence):
    return {"kind": kind, "severity": severity, "message": message, "est_ids": sorted(set(est_ids)),
            "evidence": evidence}


def _mad_scale(x):
    med = float(np.median(x))
    return med, 1.4826 * float(np.median(np.abs(np.asarray(x) - med)))


# ------------------------------------------------------------------ emissions
def emission_outliers(est_id, est_name, periods, values):
    """periods/values: one entry per period. Returns a list of alerts (empty when the series is too short)."""
    parsed = [(parse_period(p), float(v)) for p, v in zip(periods, values)]
    valid = [(k, v) for k, v in parsed if k is not None]
    if not valid:
        return []
    kinds = [k[0] for k, _ in valid]
    kind = max(set(kinds), key=kinds.count)
    pts = sorted((k[1], v) for k, v in valid if k[0] == kind)
    if len(pts) < MIN_PERIODS:
        return []

    t = np.array([p[0] for p in pts], dtype=float)
    y = np.array([p[1] for p in pts], dtype=float)
    slope, intercept, _, _ = stats.theilslopes(y, t)               # a trend that one outlier can't drag
    expected = intercept + slope * t
    resid = y - expected
    med, scale = _mad_scale(resid)
    scale = max(scale, LEVEL_FLOOR * float(np.mean(np.abs(y))), 1e-9)

    out = []
    for ti, yi, ei, ri in zip(t, y, expected, resid):
        z = (ri - med) / scale
        if abs(z) >= Z_EMISSION:
            direction = "above" if z > 0 else "below"
            out.append(_alert(
                "emission_outlier", "high" if abs(z) >= Z_EMISSION_HIGH else "medium",
                f"{est_name}: {period_label(kind, ti)} reported {yi:,.0f} kg, {direction} the ~{max(ei, 0):,.0f} kg "
                f"its own trend predicts (robust z = {z:+.1f}).",
                [est_id], est_id=est_id, period=period_label(kind, ti), reported_kg=round(yi, 1),
                expected_kg=round(float(ei), 1), z=round(float(z), 2)))
    return out


# ------------------------------------------------------------------ trades
def _prior_price_alert(trades):
    out = []
    for i, tr in enumerate(trades):
        prior = [t["price"] for t in trades[max(0, i - PRICE_WINDOW):i]]
        if len(prior) < PRICE_MIN_HISTORY:
            continue
        med, scale = _mad_scale(prior)
        if med <= 0:
            continue
        scale = max(scale, LEVEL_FLOOR * med)
        z, rel = (tr["price"] - med) / scale, (tr["price"] - med) / med
        if abs(z) >= PRICE_Z and abs(rel) >= PRICE_MIN_REL_DEV:
            out.append(_alert(
                "price_outlier", "high" if abs(rel) >= PRICE_HIGH_REL_DEV else "medium",
                f"Trade {tr['id']} executed at ₹{tr['price']:.2f}, {rel:+.0%} vs the ₹{med:.2f} median of the "
                f"{len(prior)} trades before it.",
                [tr["seller"], tr["buyer"]], transaction_id=tr["id"], price=tr["price"], median=round(med, 2),
                deviation_pct=round(rel * 100, 1), z=round(float(z), 2)))
    return out


def _round_trips(trades):
    out, seen = [], {}
    for tr in trades:
        for prev in seen.get((tr["buyer"], tr["seller"]), []):          # an earlier trade in the REVERSE direction
            if (tr["day_n"] - prev["day_n"]) > WASH_WINDOW_DAYS:
                continue
            if abs(tr["qty"] - prev["qty"]) <= WASH_QTY_TOLERANCE * max(tr["qty"], prev["qty"]):
                out.append((frozenset((tr["seller"], tr["buyer"])), prev, tr))
        seen.setdefault((tr["seller"], tr["buyer"]), []).append(tr)

    by_pair = {}
    for pair, a, b in out:
        by_pair.setdefault(pair, []).append((a, b))
    alerts = []
    for pair, items in by_pair.items():
        ids = sorted({t["id"] for a, b in items for t in (a, b)})
        a, b = items[0]
        n = len(items)
        alerts.append(_alert(
            "round_trip", "high" if n >= ROUND_TRIPS_HIGH else "medium" if n >= ROUND_TRIPS_MEDIUM else "low",
            f"Credits went {a['seller_name']} → {a['buyer_name']} and back within {WASH_WINDOW_DAYS} days for a "
            f"similar quantity ({n} round trip(s); trades {ids}). A wash-trading indicator, but it also happens "
            f"by chance between a few active participants, so review before concluding anything.",
            list(pair), transactions=ids, round_trips=n))
    return alerts


def _bursts(trades):
    per = {}
    for tr in trades:
        for est in (tr["seller"], tr["buyer"]):
            per.setdefault((est, tr["day"]), []).append(tr["id"])
    names = {}
    for tr in trades:
        names[tr["seller"]], names[tr["buyer"]] = tr["seller_name"], tr["buyer_name"]
    out = []
    for (est, day), ids in per.items():
        if len(ids) >= BURST_MEDIUM:
            out.append(_alert("burst", "high" if len(ids) >= BURST_HIGH else "medium",
                              f"{names[est]} was party to {len(ids)} trades on {day}.", [est],
                              est_id=est, day=day, trades=len(ids)))
    return out


def _concentration(trades):
    per = {}
    for tr in trades:
        per.setdefault(tr["seller"], []).append(tr["buyer"])
        per.setdefault(tr["buyer"], []).append(tr["seller"])
    names = {}
    for tr in trades:
        names[tr["seller"]], names[tr["buyer"]] = tr["seller_name"], tr["buyer_name"]
    out = []
    for est, partners in per.items():
        if len(partners) < CONCENTRATION_MIN_TRADES:
            continue
        top = max(set(partners), key=partners.count)
        share = partners.count(top) / len(partners)
        if share >= CONCENTRATION_SHARE:
            out.append(_alert("concentration", "low",
                              f"{share:.0%} of {names[est]}'s {len(partners)} trades are with {names[top]}.",
                              [est, top], est_id=est, counterparty=top, share=round(share, 2)))
    return out


def trade_anomalies(trades):
    """trades: dicts with id, seller, buyer, seller_name, buyer_name, qty, price, day ('YYYY-MM-DD'), day_n (int)."""
    trades = sorted(trades, key=lambda t: t["id"])
    return _prior_price_alert(trades) + _round_trips(trades) + _bursts(trades) + _concentration(trades)


# ------------------------------------------------------------------ database wrapper
def load_trades(conn):
    from datetime import datetime
    rows = conn.execute(
        """SELECT t.transaction_id AS id, t.seller_est_id AS seller, t.buyer_est_id AS buyer,
                  s.est_name AS seller_name, b.est_name AS buyer_name,
                  t.credit_amount AS qty, t.price_per_credit AS price, DATE(t.created_at) AS day
           FROM Credit_Transaction t
           JOIN Establishment s ON s.est_id = t.seller_est_id
           JOIN Establishment b ON b.est_id = t.buyer_est_id
           WHERE t.status = 'Completed' ORDER BY t.transaction_id""").fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["day_n"] = datetime.strptime(d["day"], "%Y-%m-%d").toordinal()
        out.append(d)
    return out


def all_alerts(conn):
    from ..ml.data import load_emission_series
    series, _ = load_emission_series(conn)
    alerts = []
    for est_id, grp in series.groupby("est_id"):
        alerts += emission_outliers(int(est_id), grp["est_name"].iloc[0], grp["period"].tolist(),
                                    grp["emission_kg"].tolist())
    alerts += trade_anomalies(load_trades(conn))
    return sorted(alerts, key=lambda a: (SEVERITY_ORDER[a["severity"]], a["kind"]))
