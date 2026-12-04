"""Per-establishment emission forecast and limit-breach projection.

Method: ordinary least squares trend on the establishment's periodic emissions, with a
t-distribution prediction interval. It is deliberately simple - establishments typically have
only a handful of periods, and a simple model with honest uncertainty beats a clever one.

Periods are 'YYYY' (annual) or 'YYYY-MM' (monthly). Free-text periods the model can't order are
ignored (and counted). Mixed formats: the dominant one is used.

Limit logic mirrors the app's own definition (Carbon_Report_View): credit = allowed limit minus
TOTAL emissions recorded so far, so a "breach" is when cumulative emissions cross the limit.

With annual=True (what the platform uses) the limit is the ANNUAL allowance and the running total restarts every 1 January: actual_total is
the emissions of the year the series ends in, monthly steps add to it until the year turns and then count from zero for the new year, and
a yearly series compares each projected year with the allowance on its own. That matches the carbon-neutrality cycle, where a company is
neutral for a year or it is not, and it does not add old years to new ones.
"""
import re

import numpy as np
from scipy import stats

MIN_PERIODS = 3
FLAT_BAND = 0.005       # a slope under 0.5% of the average level per period counts as flat
HORIZON = 6
INTERVAL = 0.8

_PERIOD = re.compile(r"^(\d{4})(?:-(0[1-9]|1[0-2]))?$")


def parse_period(label):
    """-> ('year'|'month', time_index) or None. Month index = year*12 + month-1."""
    m = _PERIOD.match(str(label).strip())
    if not m:
        return None
    year, month = int(m.group(1)), m.group(2)
    return ("month", year * 12 + int(month) - 1) if month else ("year", year)


def period_label(kind, t):
    if kind == "year":
        return f"{int(t):04d}"
    year, month0 = divmod(int(t), 12)
    return f"{year:04d}-{month0 + 1:02d}"


def forecast_series(periods, values, actual_total, allowed_limit, horizon=HORIZON, annual=False):
    """periods/values: one entry per period (emission_kg). actual_total/allowed_limit in kg."""
    parsed = [(parse_period(p), float(v)) for p, v in zip(periods, values)]
    valid = [(k, v) for k, v in parsed if k is not None]
    ignored = len(parsed) - len(valid)
    if not valid:
        return {"available": False, "ignored_periods": ignored,
                "already_in_deficit": bool(actual_total > allowed_limit),
                "message": "No periods in YYYY or YYYY-MM format."}

    kinds = [k[0] for k, _ in valid]
    kind = max(set(kinds), key=kinds.count)                    # dominant granularity
    pts = sorted((k[1], v) for k, v in valid if k[0] == kind)
    ignored += len(valid) - len(pts)
    t = np.array([p[0] for p in pts], dtype=float)
    y = np.array([p[1] for p in pts], dtype=float)
    n = len(t)

    already_over = actual_total > allowed_limit
    base = {"ignored_periods": ignored, "n_periods": n, "granularity": kind,
            "already_in_deficit": bool(already_over)}
    if n < MIN_PERIODS:
        return {**base, "available": False,
                "message": f"Need at least {MIN_PERIODS} periods to forecast; have {n}."}

    slope, intercept = np.polyfit(t, y, 1)
    resid = y - (intercept + slope * t)
    dof = n - 2
    sigma = float(np.sqrt(np.sum(resid ** 2) / dof))
    sxx = float(np.sum((t - t.mean()) ** 2))
    tcrit = float(stats.t.ppf(0.5 + INTERVAL / 2, dof))

    steps = []
    cumulative = actual_total
    breach_in = 0 if already_over else None
    last_year = int(t[-1]) // 12 if kind == "month" else int(t[-1])
    for k in range(1, horizon + 1):
        tk = t[-1] + k
        yhat = max(0.0, float(intercept + slope * tk))
        half = tcrit * sigma * np.sqrt(1 + 1 / n + (tk - t.mean()) ** 2 / sxx)
        if annual:
            this_year = int(tk) // 12 if kind == "month" else int(tk)
            if this_year != last_year:                       # a new year: its own allowance, its own running total
                cumulative, last_year = 0.0, this_year
        cumulative += yhat
        if breach_in is None and cumulative > allowed_limit:
            breach_in = k
        steps.append({"period": period_label(kind, tk), "emission_kg": yhat,
                      "low": max(0.0, yhat - half), "high": yhat + half,
                      "cumulative_kg": cumulative})

    first = steps[0]
    return {
        **base,
        "available": True,
        "last_period": period_label(kind, t[-1]),
        "next_period": first["period"],
        "next_emission_kg": round(first["emission_kg"], 1),
        "next_low_kg": round(first["low"], 1),
        "next_high_kg": round(first["high"], 1),
        "slope_per_period_kg": round(float(slope), 1),
        "trend": ("flat" if abs(slope) <= FLAT_BAND * float(np.mean(y))
                  else "rising" if slope > 0 else "falling"),
        "confidence": "low" if n < 6 else "medium" if n < 12 else "higher",
        "breach_in_periods": breach_in,          # 0 = already over, None = not within horizon
        "breach_period": period_label(kind, t[-1] + breach_in) if breach_in else None,
        "projected_deficit_next_kg": round(max(0.0, first["cumulative_kg"] - allowed_limit), 1),
        "horizon": horizon,
        "history": [{"period": period_label(kind, ti), "emission_kg": float(yi)} for ti, yi in zip(t, y)],
        "steps": steps,
    }
