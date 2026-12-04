"""Decision support on top of the calibrated twin: pick a plan under a budget, with every method shown against the exact answer."""
import math

from ..optim import catalogue as C
from ..optim import roadmap as R
from ..optim import solvers as V
from . import twin as twin_svc

METHODS = ("enumerate", "milp", "genetic", "pso")
MAX_SPACE = 30_000                       # enumerate exactly only while the space is small enough to be quick
MULT_RANGE = (0.1, 10.0)


class OptimizeError(ValueError):
    """Bad request (the message is safe to show)."""


def clean_request(data):
    """Validate a request body into (budget, years, method, multipliers, seed). Raises OptimizeError with a plain message."""
    if not isinstance(data, dict):
        raise OptimizeError("send a JSON object")
    try:
        budget = V.check_budget(data.get("budget_inr"))
    except V.BudgetError as e:
        raise OptimizeError(str(e))
    if budget is None:
        raise OptimizeError("budget_inr is required (annual programme spend in INR)")
    years = data.get("years", 5)
    if isinstance(years, bool) or not isinstance(years, int) or not 1 <= years <= 15:
        raise OptimizeError("years must be a whole number between 1 and 15")
    method = data.get("method", "enumerate")
    if method not in METHODS:
        raise OptimizeError(f"method must be one of {', '.join(METHODS)}")
    mult = data.get("cost_multipliers") or {}
    if not isinstance(mult, dict):
        raise OptimizeError("cost_multipliers must be an object")
    for g, v in mult.items():
        if g not in C.GROUP_LABELS:
            raise OptimizeError(f"unknown intervention group {g!r}; choose from {', '.join(C.GROUP_LABELS)}")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not MULT_RANGE[0] <= v <= MULT_RANGE[1]:
            raise OptimizeError(f"cost multiplier for {g} must be between {MULT_RANGE[0]} and {MULT_RANGE[1]}")
    seed = data.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**31 - 1:
        raise OptimizeError("seed must be a non-negative integer")
    return budget, years, method, {g: float(v) for g, v in mult.items()}, seed


def assumptions():
    return {"note": "Costs are ILLUSTRATIVE assumptions, scaled to the plant's size, not market data. Override them with cost_multipliers.",
            "groups": C.GROUP_LABELS,
            "unit_costs_inr": {"renewable_premium_per_kwh": C.RENEWABLE_PREMIUM_INR_PER_KWH, "elec_eff_capex_per_kwh_saved": C.ELEC_EFF_CAPEX_PER_KWH_SAVED,
                               "fuel_eff_capex_per_gj_saved": C.FUEL_EFF_CAPEX_PER_GJ_SAVED, "fuel_switch_capex_per_gj": C.FUEL_SWITCH_CAPEX_PER_GJ,
                               "automation_capex_per_t_capacity": C.AUTOMATION_CAPEX_PER_CAP_T, "mgmt_opex_per_t_capacity": C.MGMT_OPEX_PER_CAP_T,
                               "process_capex_per_t_co2": C.PROCESS_OPT_CAPEX_PER_T_CO2},
            "fuel_price_inr_per_gj": C.FUEL_PRICE_INR_PER_GJ, "electricity_price_inr_per_kwh": C.ELEC_PRICE_INR_PER_KWH,
            "lifetimes_years": C.LIFETIME_YEARS,
            "biogenic_note": "Biomass counts as ~0 operational CO2 under GHG Protocol biogenic accounting, so switching to it looks very strong; check supply and sustainability separately."}


def excess_pct(emissions, best):
    """How much worse than the exact optimum a plan is, in percent of the optimum's emissions (0 = it found the optimum)."""
    return (emissions / best - 1) * 100.0


def _plan_view(problem, levels, recorded, label):
    e, c = problem.evaluate(levels)
    d = problem.describe(levels)
    saving_pct = (1 - e / problem.baseline) * 100.0
    return {"method": label, "levels": list(levels), "options": d["options"], "emissions_kg": e, "cost_inr": c, "saving_pct": saving_pct,
            "saving_kg": problem.baseline - e,
            "projected_actual_regulated_kg": recorded * (1 - saving_pct / 100.0) if recorded else None,
            "bill_savings_inr": sum(o["bill_savings_inr"] for o in d["options"])}


def optimise(conn, est_id, data):
    budget, years, method, mult, seed = clean_request(data)
    months, k, quality = twin_svc.build_twin(conn, est_id)
    recorded = sum(m.actual_regulated_kg for m in months)
    problem = C.Problem(months, k, mult)
    out = {"est_id": est_id, "budget_inr": budget, "years": years, "quality": quality, "baseline_kg": problem.baseline,
           "recorded_regulated_kg": recorded, "groups": [{"key": g, "label": C.GROUP_LABELS[g], "levels": [o.label for o in problem.catalogue[g]]} for g in problem.groups],
           "space_size": problem.space_size, "assumptions": assumptions()}

    results = {}
    exact = None
    if problem.space_size <= MAX_SPACE:
        exact = V.enumerate_all(problem, budget)
        results["enumerate"] = _plan_view(problem, exact["best"][0], recorded, "Exact enumeration (ground truth)")
    milp = V.milp_additive(problem, budget)
    results["milp"] = {**_plan_view(problem, milp["levels"], recorded, "MILP (additive savings)"), "additive_saving_kg": milp["additive_saving_kg"],
                       "interaction_gap_kg": milp["interaction_gap_kg"]}
    results["genetic"] = {**_plan_view(problem, V.genetic(problem, budget, seed=seed)["levels"], recorded, "Genetic algorithm")}
    results["pso"] = {**_plan_view(problem, V.pso(problem, budget, seed=seed)["levels"], recorded, "Particle swarm")}
    out["methods"] = results
    out["chosen"] = results[method if method in results else "milp"]
    if exact:
        best_e = results["enumerate"]["emissions_kg"]
        for r in results.values():
            r["excess_vs_exact_pct"] = excess_pct(r["emissions_kg"], best_e)
    out["lp_bound_additive_saving_kg"] = V.lp_bound(problem, budget)

    out["pareto"] = {"nsga2": [{"emissions_kg": e, "cost_inr": c, "levels": list(lv)} for lv, e, c in V.nsga2(problem, seed=seed)]}
    if exact:
        pts = V.enumerate_all(problem)["points"]
        out["pareto"]["exact"] = [{"emissions_kg": e, "cost_inr": c, "levels": list(lv)} for lv, e, c in V.pareto_front(pts)]
    out["roadmap"] = R.plan_roadmap(problem, budget, years)
    return out
