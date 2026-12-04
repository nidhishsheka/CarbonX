"""Plant insight: the Carbon Intelligence Engine's answer to "how are my emissions doing, and why?".

Every number on the page comes from here, and every model that produced it has NEVER seen the plant it is judging:
the benchmark is fitted on the other plants (leave-one-plant-out), so a plant's own drift cannot teach the model that
drift is normal. All of it is learned from the recorded data, nothing is typed in.

  headline        expected vs actual emissions over the latest months, as a percentage
  why             the change vs a year ago (or last month), split across operating conditions + an explicit "unexplained" line
  importance      which groups of inputs drive prediction accuracy, measured on held-out months across all plants
  response        how emissions respond to each lever for THIS plant's recent operating conditions
  options         the cheapest actionable changes that reach a target reduction
  reliability     out-of-range inputs, model disagreement, explanation stability
"""
import math

import numpy as np

from .. import dialect

from ..intelligence import dataset as D
from ..intelligence import explain as X
from ..intelligence import knobs as K
from ..intelligence import models as M
from .jsonutil import clean

MIN_OTHER_PLANTS = 5
MIN_OTHER_ROWS = 120
MIN_PLANT_MONTHS = 4
HEADLINE_MONTHS = 3
MATERIAL_PCT = 8.0                      # below this a sustained excess is not distinguishable from noise (Phase 2 finding)
RESPONSE_KNOBS = ["renewable_share", "utilization", "mgmt_score", "operating_hours"]

_CACHE = {}


def _fingerprint(conn):
    row = conn.execute("SELECT COUNT(*), COALESCE(SUM(production_t + electricity_kwh + fuel_gj), 0) FROM Ops_Period").fetchone()
    path = dialect.database_id(conn)
    return (path, int(row[0]), round(float(row[1]), 3))


def _data(conn):
    key = _fingerprint(conn)
    if key not in _CACHE:
        _CACHE.clear()                                                    # one database at a time; stale data must not linger
        _CACHE[key] = {"panel": D.build_panel(conn), "held_out": {}}
    return _CACHE[key]


def _fit(name, df, fast=True):
    return M.make_models([name], fast=fast)[name].fit(df)


def _held_out_importance(cache):
    """Permutation importance on the last 30% of months, with the model fitted on the first 70%. Computed once per data version."""
    if "importance" not in cache["held_out"]:
        panel = cache["panel"]
        cut = int(panel.t.max() * 0.7)
        train, test = panel[panel.t <= cut], panel[panel.t > cut]
        if len(train) < MIN_OTHER_ROWS or len(test) < 50:
            cache["held_out"]["importance"] = None
        else:
            model = _fit("hybrid_linear", train)
            sample = test.sample(min(len(test), 600), random_state=0)
            cache["held_out"]["importance"] = X.permutation_importance(model, sample, repeats=3, seed=0)
    return cache["held_out"]["importance"]


_round = clean


def headline(resid_log):
    """From the last months' log-residuals (actual - expected) to a plain-language verdict."""
    excess = (math.exp(float(np.mean(resid_log))) - 1.0) * 100.0
    if abs(excess) < MATERIAL_PCT:
        status, text = "normal", f"Within the normal range: {excess:+.1f}% against what a plant like yours is expected to emit."
    elif excess > 0:
        status, text = "above", f"Your emissions are {excess:.0f}% higher than expected for your production volume and operating conditions."
    else:
        status, text = "below", f"Your emissions are {abs(excess):.0f}% lower than expected for your production volume and operating conditions."
    return {"excess_pct": excess, "status": status, "text": text, "months": len(resid_log), "material_pct": MATERIAL_PCT}


def plant_insight(conn, est_id, target_pct=-10.0, compare="year"):
    cache = _data(conn)
    key = (est_id, round(float(target_pct), 3), compare)
    if key not in cache.setdefault("insights", {}):
        cache["insights"][key] = _compute(cache, est_id, target_pct, compare)
    return cache["insights"][key]


def _compute(cache, est_id, target_pct, compare):
    panel = cache["panel"]
    if panel.empty or est_id not in set(panel.est_id):
        return {"available": False, "message": "No operational data for this establishment yet. Create the plant profile and record months first."}
    mine = panel[panel.est_id == est_id].sort_values("t").reset_index(drop=True)
    others = panel[panel.est_id != est_id]
    if len(mine) < MIN_PLANT_MONTHS:
        return {"available": False, "message": f"Only {len(mine)} recorded months; at least {MIN_PLANT_MONTHS} are needed."}
    if others.est_id.nunique() < MIN_OTHER_PLANTS or len(others) < MIN_OTHER_ROWS:
        return {"available": False, "message": f"A benchmark needs at least {MIN_OTHER_PLANTS} other plants with data (found {others.est_id.nunique()})."}

    primary = _fit("hybrid_linear", others)                                # never saw this plant
    resid = mine["y"].values - primary.predict(mine)
    latest = mine.iloc[[-1]].reset_index(drop=True)

    prior_t = latest.t.iloc[0] - 12
    prev = mine[mine.t == prior_t] if compare == "year" else mine[mine.t == latest.t.iloc[0] - 1]
    if prev.empty:
        prev = mine.iloc[[-2]]
        basis = "previous recorded month"
    else:
        basis = "same month last year" if compare == "year" else "previous month"
    change = X.explain_change(primary, prev.reset_index(drop=True), latest)

    recent = mine.tail(12)
    response = [X.partial_dependence(primary, recent, k, n_grid=9) for k in RESPONSE_KNOBS]

    options = X.counterfactuals(primary, latest, target_pct=float(target_pct))

    members = {"linear": primary, "forest": _fit("hybrid_random_forest", others)}
    rel = X.reliability(members, others, latest, others.sample(min(24, len(others)), random_state=0), n_bg=10)

    return _round({
        "available": True, "est_id": est_id, "latest_period": latest.period.iloc[0], "months_recorded": len(mine),
        "benchmark_plants": int(others.est_id.nunique()),
        "headline": headline(resid[-HEADLINE_MONTHS:]),
        "series": [{"period": p, "actual_t": a / 1000, "expected_t": math.exp(e) / 1000} for p, a, e in zip(mine.period, mine.regulated_kg, primary.predict(mine))],
        "change": {**change, "basis": basis, "from_period": prev.period.iloc[0], "to_period": latest.period.iloc[0]},
        "importance": _held_out_importance(cache),
        "response": response,
        "options": options,
        "reliability": rel,
        "caveats": [
            "Benchmarks are learned from the other plants' recorded data; they describe typical behaviour, not a legal or audited standard.",
            "Attributions explain the model. Where it differs from reality, the 'not explained' line is where to look, not proof of a fault.",
            "Options are model-based estimates of what a change would do; the effort ranking uses illustrative weights, not measured costs.",
        ],
    })
