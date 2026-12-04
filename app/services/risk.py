"""Carbon risk score (0-100) per establishment: transparent and rule-based, not a fitted model.

There is no labelled history of "bad outcomes" to train on, so a learned score would be invented precision.
Instead the score is a sum of five capped components, and every point is explained:

  position    (0-35)  how much of the allowed limit has been used (flat 0 up to 50%, 25 at 100%, 35 at 125%+)
  trajectory  (0-25)  does the emission forecast cross the limit soon? (already over / within 3 / within 6 periods)
  volatility  (0-10)  how erratic period-to-period emissions are (coefficient of variation; 10 at CV >= 0.5)
  coverage    (0-10)  how much of any deficit is NOT covered by credits held
  behaviour   (0-20)  anomaly alerts involving the establishment (high 10, medium 5, low 2 each)

Bands: 0-30 Low, 31-60 Medium, 61-80 High, 81-100 Critical. The weights are judgement calls, which is why the
breakdown is always shown next to the number.
"""
import numpy as np

from ..ml.data import load_emission_series
from ..ml.emissions import HORIZON
from ..ml.outlook import KG_PER_CREDIT, emission_outlook
from .anomaly import all_alerts

BEHAVIOUR_POINTS = {"high": 10, "medium": 5, "low": 2}
BANDS = [(30, "Low"), (60, "Medium"), (80, "High"), (100, "Critical")]


def band_for(score):
    for upper, name in BANDS:
        if score <= upper:
            return name
    return "Critical"


def _position(allowed, actual):
    if allowed <= 0:
        return (35.0, "No allowed limit is set but emissions are recorded") if actual > 0 else (0.0, "No emissions recorded")
    u = actual / allowed
    if u <= 0.5:
        pts = 0.0
    elif u <= 1.0:
        pts = 25.0 * (u - 0.5) / 0.5
    else:
        pts = 25.0 + 10.0 * min(1.0, (u - 1.0) / 0.25)
    return pts, f"{u:.0%} of the allowed limit used"


def _trajectory(forecast, has_activity):
    if not forecast or not forecast.get("available"):
        if has_activity:
            return 5.0, "Too little history to project (needs 3+ periods)"
        return 0.0, "No activity recorded"
    b = forecast["breach_in_periods"]
    if b == 0:
        return (15.0, "Over the limit, but emissions are falling") if forecast["trend"] == "falling" \
            else (25.0, "Already over the limit and not improving")
    if b is None:
        return 0.0, f"No breach projected within {forecast['horizon']} periods"
    if b <= 3:
        return 20.0, f"Projected to cross the limit in {b} period(s)"
    return 10.0, f"Projected to cross the limit in {b} period(s)"


def _volatility(period_values):
    v = np.asarray(period_values, dtype=float)
    if len(v) < 4 or v.mean() <= 0:
        return 0.0, "Fewer than 4 periods: volatility not measured"
    cv = float(v.std(ddof=1) / v.mean())
    return min(10.0, 10.0 * cv / 0.5), f"Emissions vary by {cv:.0%} period to period"


def _coverage(allowed, actual, wallet_credits):
    deficit = max(0.0, actual - allowed) / KG_PER_CREDIT
    if deficit <= 0:
        return 0.0, "No deficit to cover"
    covered = min(1.0, max(0.0, wallet_credits) / deficit)
    return 10.0 * (1 - covered), f"Deficit {deficit:.2f} credits; holds {max(0.0, wallet_credits):.2f}"


def _behaviour(alerts):
    pts = sum(BEHAVIOUR_POINTS[a["severity"]] for a in alerts)
    if not alerts:
        return 0.0, "No trading or reporting alerts"
    kinds = ", ".join(sorted({a["kind"].replace("_", " ") for a in alerts}))
    return min(20.0, float(pts)), f"{len(alerts)} alert(s): {kinds}"


def score_establishment(allowed, actual, forecast, period_values, wallet_credits, alerts, has_activity=True):
    parts = [
        ("Limit position", 35) + _position(allowed, actual),
        ("Trajectory", 25) + _trajectory(forecast, has_activity),
        ("Volatility", 10) + _volatility(period_values),
        ("Coverage", 10) + _coverage(allowed, actual, wallet_credits),
        ("Behaviour", 20) + _behaviour(alerts),
    ]
    components = [{"name": n, "max": m, "points": round(min(p, m), 1), "detail": d} for n, m, p, d in parts]
    score = int(round(min(100.0, sum(c["points"] for c in components))))
    return {"score": score, "band": band_for(score), "components": components}


def risk_overview(conn, alerts=None):
    """One row per establishment, highest risk first."""
    alerts = all_alerts(conn) if alerts is None else alerts
    outlook = {r["est_id"]: r for r in emission_outlook(conn, HORIZON)}
    series, _ = load_emission_series(conn)
    periods = {int(k): g["emission_kg"].tolist() for k, g in series.groupby("est_id")}
    wallets = {r["est_id"]: r["available_credit"] for r in conn.execute("SELECT est_id, available_credit FROM Credit_Wallet")}
    by_est = {}
    for a in alerts:
        for e in a["est_ids"]:
            by_est.setdefault(e, []).append(a)

    from . import compliance
    rows = []
    for r in conn.execute("SELECT est_id, est_name, sector, allowed_limit, actual_emission, activity_count FROM Carbon_Report_View"):
        eid = r["est_id"]
        av = compliance.annual_view(conn, eid)          # limit position and coverage are about the year in focus, not all years added together
        allowed, actual = (av["allowed_kg"], av["actual_kg"]) if av["records"] else (r["allowed_limit"], r["actual_emission"])
        out = score_establishment(allowed, actual, outlook.get(eid), periods.get(eid, []),
                                  wallets.get(eid, 0.0), by_est.get(eid, []), has_activity=r["activity_count"] > 0)
        out.update(est_id=eid, est_name=r["est_name"], sector=r["sector"], n_alerts=len(by_est.get(eid, [])),
                   has_data=r["activity_count"] > 0)
        rows.append(out)
    return sorted(rows, key=lambda x: (-x["score"], x["est_name"]))
