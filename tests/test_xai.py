"""Explainable AI: exactness against closed forms and against the reference `shap` package, then truth against the simulator."""
import math

import numpy as np
import pandas as pd
import pytest

import simulate_ops as SO
from app.db import connect
from app.intelligence import dataset as D
from app.intelligence import evaluation as EV
from app.intelligence import explain as X
from app.intelligence import knobs as K
from app.intelligence import models as M

PW = "x" * 12


class Fn:
    """A model defined by a plain function of the table, so attributions have a closed form to be checked against."""
    def __init__(self, fn):
        self.fn = fn

    def predict(self, df):
        return np.asarray(self.fn(df), dtype=float)


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("xai") / "lab.db")
    SO.build(path, plants=40, months=48, seed=12, degraded=6, degradation_range=(0.18, 0.30), admin_password=PW)
    return path


@pytest.fixture(scope="module")
def panel(lab):
    return D.build_panel(connect(lab))


@pytest.fixture(scope="module")
def hybrid(panel):
    return M.make_models(["hybrid_linear"])["hybrid_linear"].fit(panel)


def row_of(panel, est, t):
    return panel[(panel.est_id == est) & (panel.t == t)].reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------- structure guards
def test_every_driver_column_belongs_to_exactly_one_group():
    seen = [c for cols in K.GROUP_COLUMNS.values() for c in cols]
    assert len(seen) == len(set(seen)), "a column appears in two groups"
    assert [c for c in D.FEATURE_SETS["drivers"] if c not in set(seen)] == []     # a new feature cannot silently escape explanation
    assert set(K.RAW_READ) <= set(seen)


def test_knobs_keep_derived_columns_consistent_and_do_not_mutate(panel):
    row = row_of(panel, 3, 30)
    before = row.copy()
    out = K.KNOBS["utilization"].apply(row, 0.5)
    assert out.utilization.iloc[0] == 0.5 and out.production_t.iloc[0] == pytest.approx(0.5 * row.capacity_t.iloc[0])
    assert out.log_production.iloc[0] == pytest.approx(math.log1p(out.production_t.iloc[0]))
    out = K.KNOBS["operating_hours"].apply(row, 400)
    assert out.operating_hours.iloc[0] == out.operating_hours_raw.iloc[0] == 400
    assert K.KNOBS["renewable_share"].apply(row, 1.7).renewable_share.iloc[0] == 1.0         # clipped to its legal range
    pd.testing.assert_frame_equal(row, before)


# --------------------------------------------------------------------------------------------------- exact Shapley
def test_additive_model_has_closed_form_attributions(panel):
    f = Fn(lambda d: 2.0 * d.utilization + 0.05 * d.avg_temp_c - 0.01 * d.age_years)
    clean = panel.dropna(subset=["avg_temp_c"])
    bg, x = clean.sample(20, random_state=0), clean.iloc[[100]]
    phi = X.shapley_groups(f, x, bg)["phi"]
    assert phi["load"] == pytest.approx(2.0 * (x.utilization.iloc[0] - bg.utilization.mean()), abs=1e-9)
    assert phi["weather"] == pytest.approx(0.05 * (x.avg_temp_c.iloc[0] - bg.avg_temp_c.mean()), abs=1e-9)
    assert phi["age"] == pytest.approx(-0.01 * (x.age_years.iloc[0] - bg.age_years.mean()), abs=1e-9)
    assert phi["energy_mix"] == pytest.approx(0, abs=1e-12) and phi["grid"] == pytest.approx(0, abs=1e-12)    # dummy players get nothing


def test_interaction_is_split_equally_between_the_two_players(panel):
    f = Fn(lambda d: d.utilization * d.mgmt_score)
    base, x = panel.iloc[[5]], panel.iloc[[200]]
    phi = X.shapley_groups(f, x, base)["phi"]
    du, dm = x.utilization.iloc[0] - base.utilization.iloc[0], x.mgmt_score.iloc[0] - base.mgmt_score.iloc[0]
    ub, mb = base.utilization.iloc[0], base.mgmt_score.iloc[0]
    assert phi["load"] == pytest.approx(du * (mb + x.mgmt_score.iloc[0]) / 2, abs=1e-12)
    assert phi["practices"] == pytest.approx(dm * (ub + x.utilization.iloc[0]) / 2, abs=1e-12)


def test_efficiency_holds_for_the_real_model(hybrid, panel):
    for i in (10, 777, 1500):
        r = X.shapley_groups(hybrid, panel.iloc[[i]], panel.sample(12, random_state=i))
        assert r["fx"] - r["base"] == pytest.approx(sum(r["phi"].values()), abs=1e-9)
        assert r["fx"] == pytest.approx(float(hybrid.predict(panel.iloc[[i]])[0]), abs=1e-9)


@pytest.mark.parametrize("which", ["forest", "lightgbm"])
def test_matches_the_reference_shap_package_on_a_nonlinear_model(panel, which):
    shap = pytest.importorskip("shap")
    cols = ["utilization", "avg_temp_c", "age_years", "renewable_share", "grid_factor"]
    groups = ["load", "weather", "age", "energy_mix", "grid"]                      # one column per group, so groups == features
    d = panel.dropna(subset=cols)
    if which == "forest":
        from sklearn.ensemble import RandomForestRegressor
        est = RandomForestRegressor(n_estimators=25, max_depth=6, random_state=0).fit(d[cols].values, d.y.values)
    else:
        lgb = pytest.importorskip("lightgbm")
        est = lgb.LGBMRegressor(n_estimators=40, max_depth=4, verbose=-1, random_state=0).fit(d[cols].values, d.y.values)
    model = Fn(lambda df: est.predict(df[cols].values))
    bg = d.sample(15, random_state=1)
    x = d.iloc[[321]]
    mine = X.shapley_groups(model, x, bg, groups)["phi"]
    ref = shap.TreeExplainer(est, data=bg[cols].values, feature_perturbation="interventional").shap_values(x[cols].values)[0]
    assert [mine[g] for g in groups] == pytest.approx(list(ref), abs=1e-6)


def test_local_explanation_is_sorted_by_size_and_reports_closure(hybrid, panel):
    e = X.local_explanation(hybrid, panel.iloc[[900]], panel.sample(10, random_state=0))
    sizes = [abs(c["log_effect"]) for c in e["contributions"]]
    assert sizes == sorted(sizes, reverse=True) and abs(e["residual_check"]) < 1e-9


# ------------------------------------------------------------------------------------------- why did emissions change
def test_change_parts_sum_exactly_to_the_observed_kg_difference(hybrid, panel):
    for est, a, b in [(3, 30, 42), (7, 5, 40), (20, 12, 36)]:
        c = X.explain_change(hybrid, row_of(panel, est, a), row_of(panel, est, b))
        assert c["sum_kg"] == pytest.approx(c["delta_kg"], rel=1e-9, abs=1e-6)
        assert c["delta_kg"] == pytest.approx(row_of(panel, est, b).regulated_kg.iloc[0] - row_of(panel, est, a).regulated_kg.iloc[0], rel=1e-9)


def test_identical_months_explain_to_zero(hybrid, panel):
    r = row_of(panel, 3, 30)
    c = X.explain_change(hybrid, r, r)
    assert c["delta_kg"] == 0 and all(abs(p["kg"]) < 1e-6 for p in c["parts"])


def test_a_pure_temperature_change_is_attributed_to_temperature_alone(panel):
    a = row_of(panel, 9, 30)
    b = K.KNOBS["avg_temp_c"].apply(a, 38.0)
    b["y"] = a["y"].iloc[0]
    oracle = M.PhysicsOracle()
    c = X.explain_change(oracle, a, b)
    parts = {p["key"]: p["log"] for p in c["parts"]}
    assert parts["weather"] == pytest.approx(float(oracle.predict(b)[0] - oracle.predict(a)[0]), abs=1e-12)
    assert all(abs(v) < 1e-12 for k, v in parts.items() if k not in ("weather", "unexplained"))
    assert parts["unexplained"] == pytest.approx(-parts["weather"], abs=1e-12)    # b's recorded y was left unchanged, so the model "over-explains"


def test_an_unexplained_shift_with_unchanged_conditions_lands_entirely_on_unexplained(hybrid, panel):
    a = row_of(panel, 11, 30)
    b = a.copy()
    b["y"] = a["y"].iloc[0] + math.log(1.30)
    c = X.explain_change(hybrid, a, b)
    parts = {p["key"]: p["log"] for p in c["parts"]}
    assert parts["unexplained"] == pytest.approx(math.log(1.30), abs=1e-12)
    assert all(abs(v) < 1e-12 for k, v in parts.items() if k != "unexplained")
    assert c["pct_change"] == pytest.approx(30.0, abs=1e-9)


def test_unexplained_part_recovers_the_planted_degradation(lab, panel):
    """Truth check. Degrading plants: compare the month before drift with a month well into it (same calendar month, so
    seasonality cancels). The unexplained share must be clearly positive and track the planted size; healthy plants must not."""
    truth = EV.degradation_truth(connect(lab))
    periods = sorted(panel.period.unique())
    leave_out = lambda est: M.make_models(["hybrid_linear"])["hybrid_linear"].fit(panel[panel.est_id != est])      # a model that never saw the plant
    found = []
    for r in truth.itertuples():
        s = periods.index(r.start_period)
        if s + 11 > 47 or s < 1:
            continue
        m = leave_out(r.est_id)
        c = X.explain_change(m, row_of(panel, r.est_id, s - 1), row_of(panel, r.est_id, s + 11))    # a year apart: same calendar month
        found.append((r.magnitude, math.exp([p["log"] for p in c["parts"] if p["key"] == "unexplained"][0]) - 1))
    assert len(found) >= 3
    assert np.median([u for _, u in found]) > 0.05
    healthy = [e for e in panel.est_id.unique() if e not in set(truth.est_id)][:10]
    ups = []
    for e in healthy:
        m = leave_out(e)
        c = X.explain_change(m, row_of(panel, e, 20), row_of(panel, e, 32))
        ups.append(math.exp([p["log"] for p in c["parts"] if p["key"] == "unexplained"][0]) - 1)
    assert abs(np.median(ups)) < 0.04


# --------------------------------------------------------------------------------------------- permutation importance
def test_permutation_importance_finds_only_what_the_model_uses(panel):
    # a model that reads temperature only and is exactly right, so shuffling anything else cannot hurt it
    sample = panel.dropna(subset=["avg_temp_c"]).sample(300, random_state=0).reset_index(drop=True)
    model = Fn(lambda d: 0.04 * d.avg_temp_c.values)
    sample["y"] = 0.04 * sample.avg_temp_c.values
    r = X.permutation_importance(model, sample, repeats=3, seed=1)
    by = {g["group"]: g["mae_increase"] for g in r["groups"]}
    assert r["baseline_mae"] == pytest.approx(0, abs=1e-12)
    assert by["weather"] > 0.05 and all(abs(v) < 1e-12 for k, v in by.items() if k != "weather")
    assert r["groups"][0]["group"] == "weather"


def test_permutation_shuffles_a_group_as_a_unit(panel):
    seen = []

    class Spy:
        def predict(self, d):
            seen.append(d.copy())
            return np.zeros(len(d))
    sample = panel.sample(200, random_state=0).reset_index(drop=True)
    sample["y"] = 0.0
    X.permutation_importance(Spy(), sample, repeats=1, seed=0, groups=["load"])
    shuffled = seen[1]
    assert not np.allclose(shuffled.utilization.values, sample.utilization.values)                    # it really moved
    np.testing.assert_allclose(shuffled.production_t.values / shuffled.capacity_t.values, shuffled.utilization.values, rtol=1e-9)   # but stayed self-consistent


def test_permutation_importance_is_deterministic_for_a_seed(hybrid, panel):
    d = panel.sample(150, random_state=0)
    a, b = X.permutation_importance(hybrid, d, repeats=2, seed=5), X.permutation_importance(hybrid, d, repeats=2, seed=5)
    assert a == b


# ------------------------------------------------------------------------------------------------ partial dependence
def test_partial_dependence_follows_the_physics_direction(hybrid, panel):
    d = panel.sample(150, random_state=0)
    ren = X.partial_dependence(hybrid, d, "renewable_share", grid=[0.0, 0.25, 0.5, 0.75, 1.0])
    assert all(b < a for a, b in zip(ren["mean_log"], ren["mean_log"][1:]))                          # more renewables, lower emissions
    assert ren["pct_vs_first"][0] == 0 and ren["pct_vs_first"][-1] < -5
    age = X.partial_dependence(hybrid, d, "age_years", grid=[2, 10, 20, 30])
    assert all(b > a for a, b in zip(age["mean_log"], age["mean_log"][1:]))                          # older plants emit more


def test_partial_dependence_sets_the_knob_without_touching_the_input(hybrid, panel):
    d = panel.sample(80, random_state=0).reset_index(drop=True)
    before = d.copy()
    out = X.partial_dependence(hybrid, d, "utilization", n_grid=6, ice_rows=len(d))
    pd.testing.assert_frame_equal(d, before)
    assert len(out["ice"]) == len(d) and len(out["ice"][0]) == 6 and len(out["grid"]) == 6
    lo, hi = np.percentile(d.utilization, [2, 98])
    assert min(out["grid"]) >= max(lo, K.KNOBS["utilization"].lo) - 1e-9 and max(out["grid"]) <= hi + 1e-9
    assert np.mean(out["ice"], axis=0) == pytest.approx(out["mean_log"], abs=1e-9)                   # the mean of the ICE curves IS the PDP


# --------------------------------------------------------------------------------------------------- counterfactuals
def test_counterfactuals_really_reach_the_target_when_reevaluated(hybrid, panel):
    row = row_of(panel, 5, 40)
    out = X.counterfactuals(hybrid, row, target_pct=-8.0)
    assert out["reached"] and out["options"]
    base = float(hybrid.predict(row)[0])
    for o in out["options"]:
        edited = row.copy()
        for ch in o["changes"]:
            edited = K.KNOBS[ch["lever"]].apply(edited, ch["to"])
        got = (math.exp(float(hybrid.predict(edited)[0]) - base) - 1) * 100
        assert got <= -8.0 + 1e-6 and got == pytest.approx(o["predicted_pct"], abs=1e-6)


def test_counterfactuals_respect_actionability_direction_and_bounds(hybrid, panel):
    row = row_of(panel, 5, 40)
    out = X.counterfactuals(hybrid, row, target_pct=-6.0, top=10)
    for o in out["options"]:
        assert 1 <= len(o["changes"]) <= 2
        for ch in o["changes"]:
            assert K.KNOBS[ch["lever"]].actionable                                                   # never "change the weather"
            if ch["lever"] == "operating_hours":
                assert ch["to"] < ch["from"]
            else:
                assert ch["to"] > ch["from"] and ch["to"] <= K.KNOBS[ch["lever"]].hi + 1e-9


def test_counterfactuals_are_ranked_by_cost_and_two_lever_options_use_both(hybrid, panel):
    out = X.counterfactuals(hybrid, row_of(panel, 5, 40), target_pct=-8.0, top=10)
    costs = [o["cost"] for o in out["options"]]
    assert costs == sorted(costs)
    two = [o for o in out["options"] if len(o["changes"]) == 2]
    assert two, "expected at least one mixed option"
    row = row_of(panel, 5, 40)
    for o in two:
        for c in o["changes"]:                                                                        # each lever carries a real share of its allowed move
            cur, end = X._bounds(row, c["lever"], {**X.DEFAULT_MAX_MOVE})
            assert abs(c["to"] - cur) >= X.MIN_SHARE_OF_MOVE * abs(end - cur) - 1e-9


def test_an_impossible_target_reports_the_best_achievable_instead(hybrid, panel):
    out = X.counterfactuals(hybrid, row_of(panel, 5, 40), target_pct=-90.0)
    assert out["reached"] is False and out["options"]
    assert all(o["reached"] is False and o["predicted_pct"] > -90.0 for o in out["options"])
    assert out["options"][0]["predicted_pct"] == min(o["predicted_pct"] for o in out["options"])


def test_counterfactual_effects_agree_with_the_true_physics(hybrid, panel):
    """Truth check. The twin IS the simulator's physics, so the model's predicted benefit of each option should match
    what the physics says the same change would do."""
    oracle = M.PhysicsOracle()
    row = row_of(panel, 5, 40)
    out = X.counterfactuals(hybrid, row, target_pct=-8.0, top=6)
    for o in out["options"]:
        edited = row.copy()
        for ch in o["changes"]:
            edited = K.KNOBS[ch["lever"]].apply(edited, ch["to"])
        truth = (math.exp(float(oracle.predict(edited)[0] - oracle.predict(row)[0])) - 1) * 100
        assert truth == pytest.approx(o["predicted_pct"], abs=3.0)


# ----------------------------------------------------------------------------------------------------- reliability
@pytest.fixture(scope="module")
def members(panel):
    return M.make_models(["hybrid_linear", "hybrid_random_forest"], fast=True)


def test_reliability_flags_extrapolation(members, panel):
    ms = {k: m.fit(panel) for k, m in members.items()}
    normal = row_of(panel, 5, 40)
    weird = K.KNOBS["avg_temp_c"].apply(normal, 60.0)
    ok = X.reliability(ms, panel, normal, panel.sample(24, random_state=0))
    bad = X.reliability(ms, panel, weird, panel.sample(24, random_state=0))
    assert [o["column"] for o in bad["outside_training"]] == ["avg_temp_c"]
    assert not ok["outside_training"] or ok["label"] in ("High", "Medium")
    assert bad["score"] > ok["score"] or bad["label"] != "High"


def test_reliability_reports_disagreement_between_models(panel):
    row = row_of(panel, 5, 40)
    a, b = Fn(lambda d: np.full(len(d), 10.0)), Fn(lambda d: np.full(len(d), 10.0 + math.log(1.20)))
    r = X.reliability({"a": a, "b": b}, panel, row, panel.sample(10, random_state=0))
    assert r["member_spread_pct"] == pytest.approx(20.0, abs=1e-9)


def test_attributions_of_a_linear_model_are_stable_across_backgrounds(panel):
    f = Fn(lambda d: 2.0 * d.utilization - 0.02 * d.age_years + 0.5 * d.mgmt_score + 0.3 * d.renewable_share)
    r = X.reliability({"f": f}, panel, row_of(panel, 5, 40), panel.sample(40, random_state=0), n_bg=20)
    assert r["attribution_rank_corr"] > 0.8
    assert r["label"] == "High"


def test_interval_is_translated_to_percent(members, panel):
    ms = {k: m.fit(panel) for k, m in list(members.items())[:1]}
    row = row_of(panel, 5, 40)
    p = float(next(iter(ms.values())).predict(row)[0])
    r = X.reliability(ms, panel, row, panel.sample(10, random_state=0), interval=(p + math.log(0.9), p + math.log(1.15)))
    assert r["interval_pct"] == pytest.approx([-10.0, 15.0], abs=1e-9)


def test_distribution_check_uses_the_central_98_percent_not_the_full_range(panel):
    d = panel.dropna(subset=["avg_temp_c"])
    p99, mx = np.percentile(d.avg_temp_c, 99), d.avg_temp_c.max()
    assert mx > p99
    row = K.KNOBS["avg_temp_c"].apply(row_of(panel, 5, 40), (p99 + mx) / 2)                           # inside the observed range, beyond its 99th percentile
    assert [o["column"] for o in X.distribution_check(d, row)] == ["avg_temp_c"]
    assert X.distribution_check(d, K.KNOBS["avg_temp_c"].apply(row, float(np.median(d.avg_temp_c)))) == []
