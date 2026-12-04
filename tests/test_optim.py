"""Optimisation: catalogue wiring, exact ground truth, LP/MILP exactness on additive worlds, GA/PSO/NSGA-II graded against enumeration,
and the multi-year roadmap checked against brute force."""
import itertools
import math

import numpy as np
import pytest

import simulate_ops as SO
from app.db import connect
from app.optim import catalogue as C
from app.optim import roadmap as R
from app.optim import solvers as V
from app.services import twin as T
from app.twin import scenario as SC
from app.twin import specs as S
from app.twin.accounting import Drivers, Effects, expected_emissions

PW = "x" * 12


# ---------------------------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("optim") / "lab.db")
    SO.build(path, plants=30, months=48, seed=12, admin_password=PW)
    return connect(path)


@pytest.fixture(scope="module")
def problems(lab):
    out = {}
    for est in (1, 2, 3):
        ms, k, _ = T.build_twin(lab, est)
        out[est] = C.Problem(ms, k)
    return out


@pytest.fixture(scope="module")
def exact(problems):
    return {e: V.enumerate_all(p) for e, p in problems.items()}


def budgets_for(points, quantiles=(0.05, 0.2, 0.5, 0.8)):
    costs = sorted(p[2] for p in points)
    return [max(costs[int(len(costs) * q)], 0.0) for q in quantiles]


SCALE = C.Scale(electricity_kwh=5_000_000, fuel_gj=60_000, process_kg=2_000_000, capacity_t=1000, fuel_type="coal",
                renewable_share=0.2, automation=0.3, mgmt_score=0.5)


# ------------------------------------------------------------------------------------------------------- catalogue
def test_catalogue_costs_follow_their_stated_formulas():
    cat = C.build_options(SCALE)
    el = cat["elec_eff"][1]                                                                  # 10%
    assert el.fields == {"eff_elec": 0.10} and el.capex_inr == pytest.approx(C.ELEC_EFF_CAPEX_PER_KWH_SAVED * 500_000)
    assert el.annualised_inr == pytest.approx(el.capex_inr / C.LIFETIME_YEARS["elec_eff"]) and el.bill_savings_inr == pytest.approx(C.ELEC_PRICE_INR_PER_KWH * 500_000)
    ren = cat["renewable"][0]
    assert ren.opex_inr == pytest.approx(C.RENEWABLE_PREMIUM_INR_PER_KWH * 5_000_000 * 0.10) and ren.capex_inr == 0
    sw = {o.fields["fuel_type"]: o for o in cat["fuel_switch"]}
    assert set(sw) == {"diesel", "natural_gas", "biomass"}                                    # only fuels with a lower factor than coal
    assert [o.fields["fuel_type"] for o in cat["fuel_switch"]] == ["diesel", "natural_gas", "biomass"]      # levels run dirtiest -> cleanest
    assert sw["biomass"].opex_inr == pytest.approx((C.FUEL_PRICE_INR_PER_GJ["biomass"] - C.FUEL_PRICE_INR_PER_GJ["coal"]) * 60_000)
    assert sw["diesel"].opex_inr == pytest.approx((C.FUEL_PRICE_INR_PER_GJ["diesel"] - C.FUEL_PRICE_INR_PER_GJ["coal"]) * 60_000) and sw["diesel"].bill_savings_inr == 0   # diesel is DEARER than coal


def test_cost_multipliers_scale_only_their_group():
    base, dear = C.build_options(SCALE), C.build_options(SCALE, {"elec_eff": 3.0})
    assert dear["elec_eff"][0].capex_inr == pytest.approx(3 * base["elec_eff"][0].capex_inr)
    assert dear["renewable"][0].opex_inr == base["renewable"][0].opex_inr


def test_options_that_cannot_help_are_left_out():
    green = C.build_options(C.Scale(5e6, 6e4, 2e6, 1000, "coal", 0.99, 0.3, 0.5))
    assert "renewable" not in green
    assert "process" not in C.build_options(C.Scale(5e6, 6e4, 0.0, 1000, "coal", 0.2, 0.3, 0.5))
    assert not {"fuel_eff", "fuel_switch"} & set(C.build_options(C.Scale(5e6, 0.0, 0.0, 1000, "coal", 0.2, 0.3, 0.5)))
    assert "fuel_switch" not in C.build_options(C.Scale(5e6, 6e4, 2e6, 1000, "biomass", 0.2, 0.3, 0.5))      # nothing cleaner than biomass
    maxed = C.build_options(C.Scale(5e6, 6e4, 2e6, 1000, "coal", 0.2, 1.0, 1.0))
    assert "automation" not in maxed and "mgmt" not in maxed


def test_levels_within_a_group_are_strictly_increasing_and_truncated_by_headroom():
    near = C.build_options(C.Scale(5e6, 6e4, 2e6, 1000, "coal", 0.80, 0.9, 0.5))
    adds = [o.fields["renewable_share_add"] for o in near["renewable"]]
    assert adds == sorted(set(adds)) and max(adds) <= 0.2 + 1e-9                              # only 0.2 of headroom
    assert [o.fields["automation_add"] for o in near["automation"]] == [pytest.approx(0.1)]   # 1.0 - 0.9


def test_do_nothing_is_the_baseline_and_every_option_helps_alone(problems):
    for p in problems.values():
        assert p.emissions([0] * len(p.groups)) == pytest.approx(p.baseline)
        for gi, g in enumerate(p.groups):
            for lvl in range(1, p.n_levels[gi] + 1):
                lv = [0] * len(p.groups)
                lv[gi] = lvl
                assert p.emissions(lv) < p.baseline


def test_plans_agree_with_an_independent_recomputation_from_the_accounting_engine(problems):
    """The catalogue -> Scenario -> twin wiring, checked by rebuilding the plan's effect by hand."""
    p = problems[3]
    best = V.enumerate_all(p, budgets_for(V.enumerate_all(p)["points"])[2])["best"][0]
    opts = {o.group: o for o in p.options_of(best)}
    total = 0.0
    for m in p.months:
        plant = m.plant
        import dataclasses
        kw = {}
        if "fuel_switch" in opts:
            kw["fuel_type"] = opts["fuel_switch"].fields["fuel_type"]
        if "automation" in opts:
            kw["automation"] = min(1.0, plant.automation + opts["automation"].fields["automation_add"])
        if "mgmt" in opts:
            kw["mgmt_score"] = min(1.0, plant.mgmt_score + opts["mgmt"].fields["mgmt_add"])
        pl = dataclasses.replace(plant, **kw)
        eff = Effects(renewable_share=min(1.0, m.renewable_share + (opts["renewable"].fields["renewable_share_add"] if "renewable" in opts else 0)),
                      eff_elec=opts["elec_eff"].fields["eff_elec"] if "elec_eff" in opts else 0, eff_fuel=opts["fuel_eff"].fields["eff_fuel"] if "fuel_eff" in opts else 0,
                      process_opt=opts["process"].fields["process_opt"] if "process" in opts else 0)
        total += expected_emissions(Drivers(m.production_t, m.operating_hours, m.temp_c, p.k), pl, eff).regulated
    assert p.emissions(best) == pytest.approx(total, rel=1e-12)


def test_evaluation_is_memoised_and_pure(problems):
    p = problems[1]
    lv = tuple([1] * len(p.groups))
    a = p.emissions(lv)
    n = len(p._memo)
    assert p.emissions(list(lv)) == a and len(p._memo) == n
    assert p.describe(lv)["levels"] == list(lv) and len(p.describe(lv)["options"]) == len(p.groups)


def test_only_restricts_the_groups(lab):
    ms, k, _ = T.build_twin(lab, 3)
    p = C.Problem(ms, k, only=("renewable", "mgmt"))
    assert p.groups == ["renewable", "mgmt"] and p.space_size == (p.n_levels[0] + 1) * (p.n_levels[1] + 1)


# -------------------------------------------------------------------------------------------------------- budgets
@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf"), "10", True])
def test_bad_budgets_are_rejected_everywhere(problems, bad):
    p = problems[1]
    for fn in (V.enumerate_all, V.milp_additive, V.lp_bound, V.genetic, V.pso):
        with pytest.raises(V.BudgetError):
            fn(p, bad)


# ------------------------------------------------------------------------------------------------ exact enumeration
def test_enumeration_covers_the_whole_space_and_the_best_is_really_the_best(problems, exact):
    for e, p in problems.items():
        assert len(exact[e]["points"]) == p.space_size == len({x[0] for x in exact[e]["points"]})
        for B in budgets_for(exact[e]["points"]):
            best = V.enumerate_all(p, B)["best"]
            feasible = [x for x in exact[e]["points"] if x[2] <= B + 1e-9]
            assert best[2] <= B + 1e-9 and best[1] == pytest.approx(min(x[1] for x in feasible))


def test_ties_go_to_the_cheaper_plan_and_a_zero_budget_still_has_an_answer(problems, exact):
    p = problems[1]
    zero = V.enumerate_all(p, 0.0)["best"]
    assert zero[2] <= 1e-9 and zero[1] <= p.baseline + 1e-6
    unlimited = V.enumerate_all(p)["best"]
    assert unlimited[1] == pytest.approx(min(x[1] for x in exact[1]["points"]))
    cheaper = [x for x in exact[1]["points"] if abs(x[1] - unlimited[1]) < 1e-3]
    assert unlimited[2] == pytest.approx(min(x[2] for x in cheaper))


def test_pareto_front_by_hand():
    pts = [((0,), 100, 0), ((1,), 90, 5), ((2,), 95, 6), ((3,), 80, 10), ((4,), 80, 12), ((5,), 70, 30), ((6,), 100, 1)]
    assert [x[0] for x in V.pareto_front(pts)] == [(0,), (1,), (3,), (5,)]                   # dominated: 2 (worse than 1), 4 (worse than 3), 6 (worse than 0)


def test_pareto_front_properties_on_real_points(exact):
    pts = exact[3]["points"]
    front = V.pareto_front(pts)
    for a, b in itertools.combinations(front, 2):
        assert not (a[1] <= b[1] and a[2] <= b[2]) and not (b[1] <= a[1] and b[2] <= a[2])  # nobody on the front dominates anybody else
    for q in pts:                                                                              # everyone off the front is dominated by someone on it
        assert any(f[1] <= q[1] + 1e-9 and f[2] <= q[2] + 1e-9 for f in front)
    assert [f[2] for f in front] == sorted(f[2] for f in front) and all(a[1] > b[1] for a, b in zip(front, front[1:]))


def test_hypervolume_by_hand():
    front = [((0,), 8.0, 1.0), ((1,), 5.0, 3.0), ((2,), 2.0, 6.0)]
    # reference (10, 10): strips of width in emissions x height to the reference cost
    assert V.hypervolume_2d(front, 10, 10) == pytest.approx((10 - 8) * 9 + (8 - 5) * 7 + (5 - 2) * 4)
    assert V.hypervolume_2d(front, 1.0, 1.0) == 0.0 and V.hypervolume_2d([], 10, 10) == 0.0
    assert V.hypervolume_2d(front[:2], 10, 10) < V.hypervolume_2d(front, 10, 10)


# ------------------------------------------------------------------------------------------ LP / MILP on additive worlds
class AdditiveWorld:
    """A made-up problem whose savings genuinely add, so the MILP's model is exactly right and it must find the true optimum."""
    def __init__(self, rng, groups=4):
        self.groups = [f"g{i}" for i in range(groups)]
        self.n_levels = [int(rng.integers(1, 4)) for _ in self.groups]
        self.saving = [sorted(rng.uniform(1, 100, n)) for n in self.n_levels]
        self.price = [sorted(rng.uniform(1, 60, n)) for n in self.n_levels]
        self.baseline = 1000.0
        self._memo = {}

    def emissions(self, lv):
        return self.baseline - sum(self.saving[g][l - 1] for g, l in enumerate(lv) if l)

    def cost(self, lv):
        return sum(self.price[g][l - 1] for g, l in enumerate(lv) if l)

    def evaluate(self, lv):
        return self.emissions(lv), self.cost(lv)


def test_milp_finds_the_exact_optimum_when_savings_really_add():
    rng = np.random.default_rng(0)
    for _ in range(25):
        w = AdditiveWorld(rng)
        best_by_budget = lambda B: min((w.emissions(lv) for lv in itertools.product(*[range(n + 1) for n in w.n_levels]) if w.cost(lv) <= B + 1e-9))
        for B in (0.0, 20.0, 60.0, 150.0, 1e9):
            r = V.milp_additive(w, B)
            assert r["emissions"] == pytest.approx(best_by_budget(B), abs=1e-6)
            assert r["cost"] <= B + 1e-6 and r["interaction_gap_kg"] == pytest.approx(0, abs=1e-6)


def test_lp_bound_dominates_the_milp_and_is_tight_when_the_budget_does_not_bind():
    rng = np.random.default_rng(1)
    for _ in range(25):
        w = AdditiveWorld(rng)
        for B in (10.0, 40.0, 120.0):
            assert V.lp_bound(w, B) >= V.milp_additive(w, B)["additive_saving_kg"] - 1e-6
        free = sum(max(s) for s in w.saving)
        assert V.lp_bound(w, 1e9) == pytest.approx(free) == pytest.approx(V.milp_additive(w, 1e9)["additive_saving_kg"])


def test_on_the_real_twin_additive_savings_overstate_and_the_gap_is_reported(problems, exact):
    for e, p in problems.items():
        for B in budgets_for(exact[e]["points"]):
            r = V.milp_additive(p, B)
            assert r["cost"] <= B + 1e-6
            assert r["interaction_gap_kg"] >= -1e-6                                            # overlapping measures can only save LESS than the sum
            assert r["true_saving_kg"] == pytest.approx(p.baseline - p.emissions(r["levels"]))
            best = V.enumerate_all(p, B)["best"][1]
            assert r["emissions"] >= best - 1e-6 and r["emissions"] <= best * 1.12            # never better than the true optimum; measured worst case ~8% worse, because overlaps mis-rank options
        assert max(V.milp_additive(p, 1e12)["interaction_gap_kg"] for _ in [0]) > 0           # with money to burn the overlaps are real


# ----------------------------------------------------------------------------------------- GA / PSO against the truth
def test_genetic_algorithm_matches_the_true_optimum_and_respects_budgets(problems, exact):
    runs = hits = 0
    for e, p in problems.items():
        for B in budgets_for(exact[e]["points"]):
            best = V.enumerate_all(p, B)["best"][1]
            for seed in range(3):
                r = V.genetic(p, B, seed=seed)
                runs += 1
                hits += r["emissions"] <= best * (1 + 1e-9)
                assert r["cost"] <= B + 1e-6 and r["emissions"] >= best - 1e-6 and r["emissions"] <= p.baseline + 1e-6
    assert hits / runs >= 0.95


def test_pso_is_usually_right_but_is_graded_honestly(problems, exact):
    excess = []
    for e, p in problems.items():
        for B in budgets_for(exact[e]["points"]):
            best = V.enumerate_all(p, B)["best"][1]
            for seed in range(3):
                r = V.pso(p, B, seed=seed)
                assert r["cost"] <= B + 1e-6 and r["emissions"] >= best - 1e-6
                excess.append(r["emissions"] / best - 1)
    assert np.median(excess) < 1e-3 and np.percentile(excess, 90) < 0.01 and max(excess) < 0.10     # measured: ~88% exact, p90 ~0.03%, worst ~4.7%; a heuristic cannot tell you it missed


@pytest.mark.parametrize("fn", [V.genetic, V.pso])
def test_heuristics_are_deterministic_for_a_seed_and_never_worse_than_doing_nothing(problems, fn):
    p = problems[2]
    a, b = fn(p, 5e6, seed=7), fn(p, 5e6, seed=7)
    assert a["levels"] == b["levels"] and a["emissions"] == b["emissions"]
    assert a["history"] == sorted(a["history"], reverse=True)                                  # best-so-far never gets worse
    assert fn(p, 0.0, seed=1)["cost"] <= 1e-9 and fn(p, 0.0, seed=1)["emissions"] <= p.baseline + 1e-6


def test_a_tiny_budget_forces_the_empty_or_free_plan(problems):
    p = problems[1]
    r = V.genetic(p, 1.0, seed=0)
    assert r["cost"] <= 1.0 + 1e-9


# ---------------------------------------------------------------------------------------------------------- NSGA-II
def test_nsga2_recovers_the_pareto_front(problems, exact):
    for e, p in problems.items():
        exf = V.pareto_front(exact[e]["points"])
        ref = (p.baseline * 1.01, max(x[2] for x in exact[e]["points"]) * 1.01)
        for seed in range(2):
            fr = V.nsga2(p, seed=seed)
            assert V.hypervolume_2d(fr, *ref) / V.hypervolume_2d(exf, *ref) >= 0.995
            for q in fr:
                assert q[1] == pytest.approx(p.emissions(q[0])) and q[2] == pytest.approx(p.cost(q[0]))       # reported objectives are real
            for a, b in itertools.combinations(fr, 2):
                assert not (a[1] <= b[1] and a[2] <= b[2]) and not (b[1] <= a[1] and b[2] <= a[2])
            assert not any(f[1] < min(x[1] for x in exact[e]["points"] if x[2] <= f[2] + 1e-9) - 1e-6 for f in fr)   # nothing beats the true front


def test_nsga2_is_deterministic_and_keeps_the_do_nothing_anchor(problems):
    p = problems[2]
    a, b = V.nsga2(p, seed=3), V.nsga2(p, seed=3)
    assert [x[0] for x in a] == [x[0] for x in b]
    assert a[0][2] <= 1e-9 or a[0][2] == min(x[2] for x in a)


def test_nondominated_sort_and_crowding_by_hand():
    objs = [(1, 5), (2, 3), (3, 1), (2, 5), (4, 4), (5, 5)]
    fronts = V._nondominated_sort(objs)
    assert sorted(fronts[0]) == [0, 1, 2] and sorted(fronts[1]) == [3, 4] and fronts[2] == [5]
    cd = V._crowding(objs, fronts[0])
    assert cd[0] == cd[2] == float("inf") and cd[1] == pytest.approx((3 - 1) / (3 - 1) + (5 - 1) / (5 - 1))


# ---------------------------------------------------------------------------------------------------------- roadmap
def tiny(lab, est=3, groups=("renewable", "elec_eff", "automation")):
    ms, k, _ = T.build_twin(lab, est)
    return C.Problem(ms, k, only=groups)


def brute_force_additive(p, budgets):
    """Best additive objective over every (level, year) assignment, checked by hand-rolled cash accounting."""
    index, s, _ = V.linearise(p)
    H = len(budgets)
    per_group = [[(None, None)] + [(lvl, y) for lvl in range(1, p.n_levels[gi] + 1) for y in range(H)] for gi in range(len(p.groups))]
    best = -1e18
    for combo in itertools.product(*per_group):
        cash = [0.0] * H
        obj = 0.0
        for gi, (lvl, y) in enumerate(combo):
            if lvl is None:
                continue
            o = p.catalogue[p.groups[gi]][lvl - 1]
            cash[y] += o.capex_inr
            for t in range(y, H):
                cash[t] += o.opex_inr
            obj += s[index.index((gi, lvl))] * (H - y)
        if all(c <= b + 1e-6 for c, b in zip(cash, budgets)):
            best = max(best, obj)
    return best


def test_roadmap_is_the_exact_optimum_of_its_model_by_brute_force(lab):
    p = tiny(lab)
    for budgets in ([3e6, 3e6, 3e6], [1e6, 8e6, 8e6], [0, 0, 20e6], [2e6, 2e6, 2e6]):
        r = R.plan_roadmap(p, budgets, 3)
        assert r["cumulative_saving_kg_additive"] == pytest.approx(brute_force_additive(p, budgets), rel=1e-7, abs=1e-3)


def test_roadmap_respects_every_budget_and_one_level_per_group(problems):
    p = problems[3]
    budgets = [4e6, 6e6, 9e6, 12e6]
    r = R.plan_roadmap(p, budgets, 4)
    cash = [0.0] * 4
    for s in r["schedule"]:
        cash[s["year"] - 1] += s["capex_inr"]
        for t in range(s["year"] - 1, 4):
            cash[t] += s["opex_inr"]
    assert all(c <= b + 1e-6 for c, b in zip(cash, budgets))
    assert [y["cash_spent_inr"] for y in r["path"]] == pytest.approx(cash)
    groups = [s["group"] for s in r["schedule"]]
    assert len(groups) == len(set(groups))


def test_roadmap_path_is_re_evaluated_on_the_real_twin(problems):
    p = problems[3]
    r = R.plan_roadmap(p, 10e6, 5)
    for y in r["path"]:
        assert y["emissions_kg"] == pytest.approx(p.emissions(y["live_levels"]))
    assert all(b["emissions_kg"] <= a["emissions_kg"] + 1e-6 for a, b in zip(r["path"], r["path"][1:]))     # installed things stay installed
    assert r["interaction_gap_kg"] >= -1e-6
    assert r["cumulative_saving_kg_true"] == pytest.approx(p.baseline * 5 - sum(y["emissions_kg"] for y in r["path"]))


def test_more_money_never_reduces_the_roadmaps_value(problems):
    p = problems[3]
    vals = [R.plan_roadmap(p, b, 4)["cumulative_saving_kg_additive"] for b in (0, 2e6, 6e6, 15e6, 80e6)]
    assert vals == sorted(vals)


def test_zero_money_means_no_capital_projects(problems):
    r = R.plan_roadmap(problems[3], 0.0, 3)
    assert all(s["capex_inr"] <= 0 for s in r["schedule"]) and r["cumulative_saving_kg_true"] >= -1e-6


def test_with_unlimited_money_everything_good_goes_in_year_one(problems):
    r = R.plan_roadmap(problems[3], 1e12, 4)
    assert r["schedule"] and all(s["year"] == 1 for s in r["schedule"])


def test_lumpy_capital_is_sequenced_not_dropped(lab):
    """One year's budget cannot afford a retrofit, but spread over time it can: the plan must wait rather than skip it."""
    p = tiny(lab, groups=("elec_eff",))
    capex = p.catalogue["elec_eff"][0].capex_inr
    r = R.plan_roadmap(p, [0.0, capex * 1.01, capex * 1.01], 3)
    assert [s["year"] for s in r["schedule"]] == [2]                                           # installed as soon as cash allows, not never


def test_roadmap_inputs_are_validated(problems):
    p = problems[1]
    for bad_budget in (-1, float("nan"), [1, 2], "5", True):
        with pytest.raises(V.BudgetError):
            R.plan_roadmap(p, bad_budget, 3)
    for bad_years in (0, 16, 2.5, "3", True):
        with pytest.raises(ValueError):
            R.plan_roadmap(p, 1e6, bad_years)
    with pytest.raises(V.BudgetError):
        R.plan_roadmap(p, [1e6, 2e6], 3)


def test_a_genuine_tie_goes_to_the_cheaper_plan():
    w = AdditiveWorld(np.random.default_rng(0), groups=2)
    w.n_levels = [2, 1]
    w.saving = [[50.0, 50.0], [10.0]]                       # levels 1 and 2 of group 0 save exactly the same
    w.price = [[30.0, 12.0], [5.0]]                         # ...but level 2 is far cheaper
    best = V.enumerate_all(w)["best"]
    assert best[0] == (2, 1) and best[2] == pytest.approx(17.0)


@pytest.mark.parametrize("seed", range(8))
def test_elitism_means_the_best_plan_found_never_gets_lost(problems, seed):
    """Small noisy populations lose their best member without elitism; with it the best-so-far curve can only go down."""
    r = V.genetic(problems[3], 12e6, seed=seed, pop=8, gens=30)
    assert r["history"] == sorted(r["history"], reverse=True)
    assert r["emissions"] <= r["history"][-1] + 1e-9                                           # the returned plan is at least the last recorded best


def test_equal_points_do_not_dominate_each_other():
    fronts = V._nondominated_sort([(1, 1), (1, 1), (2, 2), (1, 3)])
    assert [sorted(f) for f in fronts] == [[0, 1], [2, 3]]


@pytest.mark.parametrize("fuel", list(S.FUEL_FACTORS))
@pytest.mark.parametrize("share", [0.0, 0.3, 0.9])
def test_no_option_ever_has_a_negative_cost_so_a_budget_means_spend(fuel, share):
    """Regression: with illustrative prices, switching to a cheaper fuel produced a NEGATIVE running cost (a 'profit'), which
    made budgets meaningless and let the optimiser buy everything. Price savings are reported as bill savings instead."""
    cat = C.build_options(C.Scale(5e6, 6e4, 2e6, 1000, fuel, share, 0.3, 0.5))
    for opts in cat.values():
        for o in opts:
            assert o.capex_inr >= 0 and o.opex_inr >= 0 and o.annualised_inr >= 0 and o.bill_savings_inr >= 0


def test_a_cheaper_fuel_shows_up_as_bill_savings_not_negative_cost():
    cat = C.build_options(C.Scale(5e6, 6e4, 2e6, 1000, "natural_gas", 0.2, 0.3, 0.5))          # gas (1500) -> biomass (700) is cheaper
    bio = [o for o in cat["fuel_switch"] if o.fields["fuel_type"] == "biomass"][0]
    assert bio.opex_inr == 0 and bio.bill_savings_inr == pytest.approx((1500 - 700) * 6e4)


def test_every_plan_on_real_plants_costs_at_least_nothing(problems, exact):
    for e in problems:
        assert min(x[2] for x in exact[e]["points"]) == pytest.approx(0, abs=1e-9)
        assert all(x[2] >= -1e-9 for x in exact[e]["points"])


def test_repair_drops_the_least_valuable_option_per_rupee_first():
    w = AdditiveWorld(np.random.default_rng(0), groups=3)
    w.n_levels = [1, 1, 1]
    w.saving = [[100.0], [10.0], [50.0]]
    w.price = [[50.0], [1.0], [40.0]]                       # value per rupee: 2.0, 10.0, 1.25
    assert V._repair(w, (1, 1, 1), 100.0) == (1, 1, 1)      # 50 + 1 + 40 = 91 <= 100: affordable, nothing dropped
    assert V._repair(w, (1, 1, 1), 60.0) == (1, 1, 0)       # drop g2 (1.25) -> 51 <= 60
    assert V._repair(w, (1, 1, 1), 45.0) == (0, 1, 0)       # drop g2, then g0 (2.0) -> 1; the cheap, dense g1 survives
    assert V._repair(w, (1, 1, 1), 0.5) == (0, 0, 0)
    assert V._repair(w, (1, 1, 1), None) == (1, 1, 1)


def test_repair_is_deterministic_and_always_ends_affordable(problems):
    p = problems[3]
    rng = np.random.default_rng(0)
    for _ in range(50):
        plan = [int(rng.integers(0, n + 1)) for n in p.n_levels]
        B = float(rng.uniform(0, 60e6))
        out = V._repair(p, plan, B)
        assert p.cost(out) <= B + 1e-9 and out == V._repair(p, plan, B)
        assert all(o <= q for o, q in zip(out, plan))                          # it only ever removes options


def test_seed_plans_are_the_affordable_single_option_plans_best_first(problems):
    p = problems[3]
    seeds = V._single_option_plans(p, 1e12)
    assert len(seeds) == sum(p.n_levels) and all(sum(1 for x in s if x) == 1 for s in seeds)
    assert [p.emissions(s) for s in seeds] == sorted(p.emissions(s) for s in seeds)
    tiny = V._single_option_plans(p, 1.0)
    assert all(p.cost(s) <= 1.0 for s in tiny) and len(tiny) < len(seeds)
    assert V._single_option_plans(p, None) == seeds


def test_a_budget_that_fits_only_one_big_option_still_finds_it(problems, exact):
    """Regression for the needle-in-a-haystack failure of random repair: when the budget affords one high-value, high-cost
    option, random plans almost never keep it, and the swarm returned 'do nothing' (once 1,650% worse than the optimum)."""
    for e, p in problems.items():
        index, s, c = V.linearise(p)
        j = int(np.argmax(s))                                              # the single most valuable option
        B = float(c[j]) * 1.0001
        best = V.enumerate_all(p, B)["best"][1]
        for fn in (V.genetic, V.pso):
            assert fn(p, B, seed=0)["emissions"] <= best * 1.10
