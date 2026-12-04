"""Five ways to choose a plan, deliberately side by side.

Because a plan is a short vector of small integers, the whole space is enumerable, so `enumerate_all` returns the TRUE
optimum and the true Pareto front. Every other method is graded against it:

  enumerate_all   exact, by brute force on the real (non-linear, interacting) twin. Ground truth.
  milp_additive   Mixed-Integer Linear Programme (scipy/HiGHS). Needs a LINEAR model, so each option's saving is measured
                  alone and savings are assumed to add. They do not (renewables and efficiency overlap), so the plan is then
                  re-evaluated on the real twin and the interaction error is reported, not hidden.
  lp_bound        the same model with integrality relaxed: a fast upper bound that says how good any plan could possibly be
                  in the additive world (the MILP-vs-LP gap says how much integrality costs).
  genetic         a genetic algorithm on the true twin (tournament selection, uniform crossover, point mutation, elitism, repair).
  pso             particle swarm on the true twin (continuous positions rounded to levels, repair).
  nsga2           NSGA-II, a multi-objective genetic algorithm: the emissions-vs-cost Pareto front without choosing a budget.

Budgets are enforced by REPAIR (drop the least valuable option per rupee until affordable) and the heuristics are seeded with every affordable
single-option plan, never by hoping a penalty works.
"""
import itertools

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp


class BudgetError(ValueError):
    pass


def check_budget(budget):
    """A budget is annual programme spend: None (no limit) or a finite number >= 0. The empty plan costs 0, so it is always affordable."""
    if budget is None:
        return None
    if isinstance(budget, bool) or not isinstance(budget, (int, float)) or budget != budget or budget in (float("inf"), float("-inf")) or budget < 0:
        raise BudgetError("budget must be a number >= 0 (annual programme spend in INR)")
    return float(budget)


# --------------------------------------------------------------------------------------------------------- exact
def all_plans(problem):
    return itertools.product(*[range(n + 1) for n in problem.n_levels])


def enumerate_all(problem, budget=None):
    """Every plan as (levels, emissions, cost), and the best affordable one (lowest emissions; the cheaper plan wins ties)."""
    budget = check_budget(budget)
    pts = [(lv, *problem.evaluate(lv)) for lv in all_plans(problem)]
    ok = [p for p in pts if budget is None or p[2] <= budget + 1e-9]
    best = min(ok, key=lambda p: (round(p[1], 6), p[2])) if ok else None
    return {"best": best, "points": pts}


def pareto_front(points):
    """Non-dominated (levels, emissions, cost) triples, minimising both emissions and cost; sorted by cost."""
    pts = sorted(points, key=lambda p: (p[2], p[1]))
    front, best_e = [], float("inf")
    for p in pts:
        if p[1] < best_e - 1e-9:
            front.append(p)
            best_e = p[1]
    return front


def hypervolume_2d(front, ref_emissions, ref_cost):
    """Area dominated by a (emissions, cost) front within the reference point; larger is better. Points beyond the reference add nothing."""
    pts = sorted(((e, c) for _, e, c in front if e < ref_emissions and c < ref_cost), key=lambda t: t[1])
    area, prev_e = 0.0, ref_emissions
    for e, c in pts:
        if e < prev_e:
            area += (prev_e - e) * (ref_cost - c)
            prev_e = e
    return area


# ----------------------------------------------------------------------------------------------- linear programmes
def linearise(problem):
    """Each option alone: (saving in kg versus baseline, annualised cost), in one flat list aligned with `index`."""
    index, saving, cost = [], [], []
    for gi, g in enumerate(problem.groups):
        for lvl in range(1, problem.n_levels[gi] + 1):
            lv = [0] * len(problem.groups)
            lv[gi] = lvl
            index.append((gi, lvl))
            saving.append(problem.baseline - problem.emissions(lv))
            cost.append(problem.cost(lv))
    return index, np.array(saving), np.array(cost)


def _lp_parts(problem, budget):
    index, s, c = linearise(problem)
    n = len(index)
    A = np.zeros((len(problem.groups) + 1, n))
    for j, (gi, _) in enumerate(index):
        A[gi, j] = 1.0
    A[-1] = c
    ub = np.ones(len(problem.groups) + 1)
    ub[-1] = budget if budget is not None else np.inf
    return index, s, c, A, ub


def milp_additive(problem, budget):
    budget = check_budget(budget)
    index, s, c, A, ub = _lp_parts(problem, budget)
    res = milp(c=-s, constraints=LinearConstraint(A, -np.inf, ub), integrality=np.ones(len(index)), bounds=Bounds(0, 1), options={"disp": False})
    if not res.success:
        raise RuntimeError(f"MILP failed: {res.message}")
    levels = [0] * len(problem.groups)
    for x, (gi, lvl) in zip(res.x, index):
        if x > 0.5:
            levels[gi] = lvl
    e = problem.emissions(levels)
    additive = float(s @ np.round(res.x))
    return {"levels": tuple(levels), "additive_saving_kg": additive, "true_saving_kg": problem.baseline - e,
            "interaction_gap_kg": additive - (problem.baseline - e), "emissions": e, "cost": problem.cost(levels)}


def lp_bound(problem, budget):
    """Upper bound on the ADDITIVE saving (integrality relaxed). Not a bound on the true twin, which has overlaps."""
    budget = check_budget(budget)
    index, s, c, A, ub = _lp_parts(problem, budget)
    res = linprog(c=-s, A_ub=A, b_ub=ub, bounds=(0, 1), method="highs")
    if not res.success:
        raise RuntimeError(f"LP failed: {res.message}")
    return float(-res.fun)


# --------------------------------------------------------------------------------------------- shared GA / PSO helpers
def _value_density(problem):
    """Standalone saving per rupee of each option, computed once per problem. Used to decide what to drop first."""
    if not hasattr(problem, "_density"):
        index, saving, cost = linearise(problem)
        problem._density = {ix: (s / c if c > 0 else float("inf")) for ix, s, c in zip(index, saving, cost)}
    return problem._density


def _repair(problem, levels, budget):
    """Make a plan affordable by dropping, one at a time, the active option that saves the least per rupee spent.
    Deterministic, and it always terminates (the empty plan costs 0).

    How I got here (each step measured on 6 plants x 5 budgets x 3 seeds against exact enumeration, and kept as a regression test):
      random dropping            a budget that fits ONE high-value, high-cost option loses it almost every time; the swarm
                                 returned 'do nothing', once 1,650% worse than the optimum
      greedy dropping alone      fixes that for the swarm but strips the big option in favour of cheap dense ones (greedy-knapsack
                                 trap), so on a needle budget both heuristics settled for a bundle of small wins
      + seeding with single-option plans    fixes the needle for both: GA exact in 100% of runs, PSO in 88% (worst case 4.7%)
      greedy/random mixes (70%, 85% greedy)  strictly WORSE for PSO (71-77% exact, worst case up to 80%): diversity from noisy
                                 repair did not help, so the random branch was removed"""
    levels = [int(x) for x in levels]
    if budget is None:
        return tuple(levels)
    density = _value_density(problem)
    while problem.cost(levels) > budget + 1e-9:
        active = [i for i, x in enumerate(levels) if x > 0]
        levels[min(active, key=lambda i: density[(i, levels[i])])] = 0
    return tuple(levels)


def _single_option_plans(problem, budget):
    """Every affordable plan that buys exactly one option, best first. Seeding the search with these puts any single
    high-value option in the population from generation zero, so a budget that fits just one is never a needle in a haystack."""
    G, out = len(problem.groups), []
    for gi in range(G):
        for lvl in range(1, problem.n_levels[gi] + 1):
            lv = [0] * G
            lv[gi] = lvl
            if budget is None or problem.cost(lv) <= budget + 1e-9:
                out.append(tuple(lv))
    return sorted(out, key=problem.emissions)


def _random_plan(problem, rng):
    return [int(rng.integers(0, n + 1)) for n in problem.n_levels]


def genetic(problem, budget, seed=0, pop=40, gens=40, elite=2, tournament=3):
    budget = check_budget(budget)
    rng = np.random.default_rng(seed)
    G = len(problem.groups)
    seeds = _single_option_plans(problem, budget)[: pop // 2]
    popn = seeds + [_repair(problem, _random_plan(problem, rng), budget) for _ in range(pop - len(seeds))]
    popn[-1] = tuple([0] * G)                                             # keep "do nothing" in the gene pool
    history = []
    for _ in range(gens):
        fit = np.array([problem.emissions(p) for p in popn])
        order = np.argsort(fit)
        history.append(float(fit[order[0]]))
        nxt = [popn[i] for i in order[:elite]]
        while len(nxt) < pop:
            def pick():
                cand = rng.integers(0, pop, tournament)
                return popn[int(cand[np.argmin(fit[cand])])]
            a, b = pick(), pick()
            mask = rng.random(G) < 0.5
            child = [x if m else y for x, y, m in zip(a, b, mask)]
            for i in range(G):
                if rng.random() < 1.0 / G:
                    child[i] = int(rng.integers(0, problem.n_levels[i] + 1))
            nxt.append(_repair(problem, child, budget))
        popn = nxt
    fit = np.array([problem.emissions(p) for p in popn])
    best = popn[int(np.argmin(fit))]
    return {"levels": best, "emissions": float(fit.min()), "cost": problem.cost(best), "history": history, "evaluations": len(problem._memo)}


def pso(problem, budget, seed=0, swarm=30, iters=40, w=0.72, c1=1.5, c2=1.5):
    budget = check_budget(budget)
    rng = np.random.default_rng(seed)
    G = len(problem.groups)
    hi = np.array(problem.n_levels, dtype=float)
    to_levels = lambda x: _repair(problem, np.clip(np.rint(x), 0, hi), budget)
    x = rng.random((swarm, G)) * (hi + 1) - 0.5
    for i, plan in enumerate(_single_option_plans(problem, budget)[: swarm // 2]):          # seed half the swarm with the best single-option plans
        x[i] = plan
    v = (rng.random((swarm, G)) - 0.5) * (hi + 1) * 0.5
    pbest, pfit = x.copy(), np.array([problem.emissions(to_levels(p)) for p in x])
    g = int(np.argmin(pfit))
    gbest, gfit = pbest[g].copy(), float(pfit[g])
    history = [gfit]
    for _ in range(iters):
        r1, r2 = rng.random((swarm, G)), rng.random((swarm, G))
        v = np.clip(w * v + c1 * r1 * (pbest - x) + c2 * r2 * (gbest - x), -(hi + 1), hi + 1)
        x = np.clip(x + v, -0.5, hi + 0.5)
        f = np.array([problem.emissions(to_levels(p)) for p in x])
        better = f < pfit
        pbest[better], pfit[better] = x[better], f[better]
        g = int(np.argmin(pfit))
        if pfit[g] < gfit:
            gbest, gfit = pbest[g].copy(), float(pfit[g])
        history.append(gfit)
    best = to_levels(gbest)
    return {"levels": best, "emissions": problem.emissions(best), "cost": problem.cost(best), "history": history, "evaluations": len(problem._memo)}


# ---------------------------------------------------------------------------------------------------------- NSGA-II
def _nondominated_sort(objs):
    """Fronts (lists of indices), minimising both objectives."""
    n = len(objs)
    dominated_by = [[] for _ in range(n)]
    count = np.zeros(n, dtype=int)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if objs[i][0] <= objs[j][0] and objs[i][1] <= objs[j][1] and (objs[i][0] < objs[j][0] or objs[i][1] < objs[j][1]):
                dominated_by[i].append(j)
            elif objs[j][0] <= objs[i][0] and objs[j][1] <= objs[i][1] and (objs[j][0] < objs[i][0] or objs[j][1] < objs[i][1]):
                count[i] += 1
    fronts, current = [], [i for i in range(n) if count[i] == 0]
    while current:
        fronts.append(current)
        nxt = []
        for i in current:
            for j in dominated_by[i]:
                count[j] -= 1
                if count[j] == 0:
                    nxt.append(j)
        current = nxt
    return fronts


def _crowding(objs, front):
    d = {i: 0.0 for i in front}
    for m in (0, 1):
        srt = sorted(front, key=lambda i: objs[i][m])
        d[srt[0]] = d[srt[-1]] = float("inf")
        span = objs[srt[-1]][m] - objs[srt[0]][m]
        if span <= 0:
            continue
        for a, b, c in zip(srt, srt[1:], srt[2:]):
            d[b] += (objs[c][m] - objs[a][m]) / span
    return d


def nsga2(problem, seed=0, pop=60, gens=50):
    rng = np.random.default_rng(seed)
    G = len(problem.groups)
    popn = {tuple(_random_plan(problem, rng)) for _ in range(pop)} | {tuple([0] * G)}
    popn = list(popn)
    for _ in range(gens):
        objs = [problem.evaluate(p) for p in popn]
        fronts = _nondominated_sort(objs)
        rank, crowd = {}, {}
        for r, f in enumerate(fronts):
            for i in f:
                rank[i] = r
            crowd.update(_crowding(objs, f))
        def pick():
            a, b = rng.integers(0, len(popn), 2)
            return popn[a] if (rank[a], -crowd[a]) < (rank[b], -crowd[b]) else popn[b]
        children = []
        while len(children) < pop:
            a, b = pick(), pick()
            mask = rng.random(G) < 0.5
            child = [x if m else y for x, y, m in zip(a, b, mask)]
            for i in range(G):
                if rng.random() < 1.0 / G:
                    child[i] = int(rng.integers(0, problem.n_levels[i] + 1))
            children.append(tuple(child))
        merged = list(dict.fromkeys(popn + children))
        objs = [problem.evaluate(p) for p in merged]
        nxt = []
        for f in _nondominated_sort(objs):
            if len(nxt) + len(f) <= pop:
                nxt.extend(merged[i] for i in f)
            else:
                cd = _crowding(objs, f)
                nxt.extend(merged[i] for i in sorted(f, key=lambda i: -cd[i])[: pop - len(nxt)])
                break
        popn = nxt
    pts = [(p, *problem.evaluate(p)) for p in popn]
    return pareto_front(pts)
