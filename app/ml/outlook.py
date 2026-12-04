"""Combines emission forecasts into the market picture the pricing engine will consume:

    emission forecast  ->  credits needed (demand)  vs  credits listed (supply)  ->  pressure

1 credit = 1 tCO2e = 1000 kg (the convention used by Carbon_Report_View).
"""
from .data import load_emission_series
from .emissions import HORIZON, forecast_series

KG_PER_CREDIT = 1000.0


def emission_outlook(conn, horizon=HORIZON):
    """Per-establishment projection against the ANNUAL allowance: this year's emissions so far, then forecast months added to them until the
    year turns (see forecast_series, annual=True). Establishments without annual records fall back to the cumulative figures."""
    from ..services import compliance
    series, limits = load_emission_series(conn)
    out = []
    for est_id, grp in series.groupby("est_id"):
        lim = limits[limits["est_id"] == est_id]
        if lim.empty:
            continue
        av = compliance.annual_view(conn, int(est_id))
        if av["records"]:
            allowed, actual = float(av["allowed_kg"]), float(av["actual_kg"])
        else:
            allowed, actual = float(lim["allowed_limit"].iloc[0]), float(lim["actual_emission"].iloc[0])
        r = forecast_series(grp["period"].tolist(), grp["emission_kg"].tolist(), actual, allowed, horizon, annual=True)
        r.update(est_id=int(est_id), est_name=grp["est_name"].iloc[0],
                 allowed_limit_kg=allowed, actual_emission_kg=actual)
        out.append(r)
    return sorted(out, key=lambda r: r["est_name"])


def market_outlook(conn, horizon=HORIZON):
    per_est = emission_outlook(conn, horizon)

    needed_now = needed_next = 0.0
    for r in per_est:
        deficit_now = max(0.0, r["actual_emission_kg"] - r["allowed_limit_kg"])
        needed_now += deficit_now
        # forecastable establishments contribute their projected deficit; others their known one
        needed_next += r["projected_deficit_next_kg"] if r["available"] else deficit_now
    needed_now /= KG_PER_CREDIT
    needed_next /= KG_PER_CREDIT

    supply = conn.execute(
        "SELECT COALESCE(SUM(remaining_credit), 0) FROM Credit_Listing WHERE status = 'Active'"
    ).fetchone()[0]

    if needed_next == 0:
        pressure, label = 0.0, "No projected demand"
    elif supply <= 0:
        pressure, label = None, "Tight (nothing listed)"
    else:
        pressure = needed_next / supply
        label = "Tight" if pressure >= 1 else "Balanced" if pressure >= 0.5 else "Loose"

    return {
        "establishments": per_est,
        "forecastable": sum(1 for r in per_est if r["available"]),
        "at_risk": [r for r in per_est if r["available"] and r["breach_in_periods"] is not None],
        "credits_needed_now": round(needed_now, 2),
        "credits_needed_next": round(needed_next, 2),
        "credits_listed": round(float(supply), 2),
        "pressure": None if pressure is None else round(pressure, 2),
        "pressure_label": label,
    }
