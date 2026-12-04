"""A multi-year decarbonisation roadmap under annual cash budgets.

Question: which interventions, in which year, to cut the most emissions over the planning horizon when each year's spend
is capped? Capital costs are lumpy (paid in the year of installation) and running costs recur, so SEQUENCING matters:
cheap high-impact things go first, big capital items wait for budget room, and an item installed early saves for longer.

Model (a Mixed-Integer Linear Programme, solved exactly by HiGHS):
  x[o, y] = 1 if option o goes live at the start of year y (0-indexed)
  maximise   sum_{o,y} saving_o * (H - y) * x[o, y]                   saving_o = option o's annual saving measured ALONE
  subject to at most one level of each group, ever                    (you cannot install two efficiency retrofits)
             capex spent in year t + running cost of everything live in year t  <=  budget_t

The additive-savings assumption is the weak point: overlapping measures save less together than separately. So the chosen
schedule is then re-evaluated YEAR BY YEAR on the real, interacting twin, and both numbers are returned with their gap.
"""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .solvers import BudgetError, linearise


def _budgets(budget, years):
    if isinstance(budget, (list, tuple)):
        if len(budget) != years:
            raise BudgetError(f"give one budget per year ({years}) or a single number")
        vals = list(budget)
    else:
        vals = [budget] * years
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or v in (float("inf"), float("-inf")) or v < 0:
            raise BudgetError("every yearly budget must be a number >= 0 (INR of cash spend that year)")
    return [float(v) for v in vals]


def plan_roadmap(problem, budget, years=5):
    if not isinstance(years, int) or isinstance(years, bool) or not 1 <= years <= 15:
        raise ValueError("years must be a whole number between 1 and 15")
    B = _budgets(budget, years)
    index, saving, _ = linearise(problem)
    opts = [problem.catalogue[problem.groups[gi]][lvl - 1] for gi, lvl in index]
    n = len(opts)
    nv = n * years                                                         # variable (o, y) -> o * years + y
    var = lambda o, y: o * years + y

    rows, ub = [], []
    for gi in range(len(problem.groups)):                                  # at most one install per group, ever
        r = np.zeros(nv)
        for o, (g2, _) in enumerate(index):
            if g2 == gi:
                r[[var(o, y) for y in range(years)]] = 1.0
        rows.append(r)
        ub.append(1.0)
    for t in range(years):                                                 # cash in year t
        r = np.zeros(nv)
        for o, opt in enumerate(opts):
            r[var(o, t)] += opt.capex_inr
            for y in range(t + 1):
                r[var(o, y)] += opt.opex_inr
        rows.append(r)
        ub.append(B[t])
    obj = np.zeros(nv)
    for o in range(n):
        for y in range(years):
            obj[var(o, y)] = saving[o] * (years - y)
    res = milp(c=-obj, constraints=LinearConstraint(np.array(rows), -np.inf, np.array(ub)), integrality=np.ones(nv),
               bounds=Bounds(0, 1), options={"disp": False})
    if not res.success:
        raise RuntimeError(f"roadmap MILP failed: {res.message}")

    x = np.round(res.x).astype(int)
    schedule = []
    for o, (gi, lvl) in enumerate(index):
        for y in range(years):
            if x[var(o, y)]:
                schedule.append({"year": y + 1, "group": problem.groups[gi], "level": lvl, "label": opts[o].label,
                                 "capex_inr": opts[o].capex_inr, "opex_inr": opts[o].opex_inr, "annual_saving_kg_alone": float(saving[o])})
    schedule.sort(key=lambda s: (s["year"], s["group"]))

    path, true_total, base_total = [], 0.0, problem.baseline * years
    for t in range(years):
        levels = [0] * len(problem.groups)
        for s in schedule:
            if s["year"] - 1 <= t:
                levels[problem.groups.index(s["group"])] = s["level"]
        e = problem.emissions(levels)
        cash = sum(s["capex_inr"] for s in schedule if s["year"] - 1 == t) + sum(s["opex_inr"] for s in schedule if s["year"] - 1 <= t)
        true_total += e
        path.append({"year": t + 1, "emissions_kg": e, "baseline_kg": problem.baseline, "saving_pct": (1 - e / problem.baseline) * 100.0,
                     "cash_spent_inr": cash, "budget_inr": B[t], "live_levels": list(levels)})
    additive = float(obj @ np.round(res.x))
    return {"years": years, "budgets": B, "schedule": schedule, "path": path,
            "cumulative_saving_kg_true": base_total - true_total, "cumulative_saving_kg_additive": additive,
            "interaction_gap_kg": additive - (base_total - true_total), "baseline_kg": problem.baseline}
