"""The what-if engine: hand-computed effects, calibration, invariants, and a forecast checked against simulator truth."""
import math

import numpy as np
import pytest

import simulate_ops as SO
from app.db import connect
from app.services import twin as T
from app.twin import scenario as SC
from app.twin import specs as S
from app.twin.accounting import Activity, Drivers, Effects, Plant, emissions, expected_activity, expected_emissions
from app.twin.scenario import Scenario, ScenarioError

PW = "x" * 12


def plant(**kw):
    base = dict(sector="steel", fuel_type="coal", grid_factor=0.8, capacity_t=1000, age_years=10, mgmt_score=0.5, automation=0.3)
    base.update(kw)
    return Plant(**base)


def months_from_physics(k=1.0, n=12, **pkw):
    """A synthetic plant whose recorded emissions ARE the physics with a hidden intensity multiplier k."""
    p, out = plant(**pkw), []
    for i in range(n):
        prod = 600 + 40 * math.sin(i) + 10 * i
        hours, temp, share = 600 + 5 * i, 18 + 12 * math.sin(i / 2), 0.1
        b = expected_emissions(Drivers(prod, hours, temp, intensity_extra=k), p, Effects(renewable_share=share))
        out.append(SC.MonthState(f"2025-{i + 1:02d}", p, prod, hours, temp, share, b.regulated))
    return out


# ---------------------------------------------------------------------------------------------------- validation
@pytest.mark.parametrize("kw", [dict(renewable_share_set=1.2), dict(eff_elec=0.9), dict(production_change_pct=-80), dict(fuel_type="peat"),
                                dict(temp_offset_c=float("nan")), dict(mgmt_add=-0.1), dict(eff_fuel=True), dict(grid_factor="0.5")])
def test_impossible_scenarios_are_refused_with_a_reason(kw):
    with pytest.raises(ScenarioError):
        Scenario(**kw)


def test_from_dict_rejects_unknown_fields_and_non_objects():
    with pytest.raises(ScenarioError, match="unknown"):
        Scenario.from_dict({"renewables": 0.5})
    with pytest.raises(ScenarioError):
        Scenario.from_dict([1, 2])
    assert Scenario.from_dict({"label": "x", "eff_elec": 0.1}).eff_elec == 0.1


def test_every_lever_range_is_enforced_at_both_ends():
    for name, (lo, hi, _, _) in SC.LEVERS.items():
        Scenario(**{name: lo})
        Scenario(**{name: hi})
        with pytest.raises(ScenarioError):
            Scenario(**{name: hi + 1e-6})
        with pytest.raises(ScenarioError):
            Scenario(**{name: lo - 1e-6})


# ---------------------------------------------------------------------------------------------------- calibration
def test_calibration_recovers_a_hidden_plant_factor():
    for k_true in (0.8, 1.0, 1.17, 1.6):
        k, q = SC.calibrate(months_from_physics(k_true))
        assert k == pytest.approx(k_true, abs=1e-8) and q["calibrated"] and q["monthly_rms_error_pct"] < 1e-5


def test_calibrated_twin_reproduces_the_recorded_total_exactly():
    ms = months_from_physics(1.3)
    k, _ = SC.calibrate(ms)
    assert SC.regulated_total(ms, k) == pytest.approx(sum(m.actual_regulated_kg for m in ms), rel=1e-9)


def test_calibration_says_so_when_the_physics_cannot_match():
    ms = months_from_physics(1.0)
    crazy = [SC.MonthState(m.period, m.plant, m.production_t, m.operating_hours, m.temp_c, m.renewable_share, m.actual_regulated_kg * 50) for m in ms]
    k, q = SC.calibrate(crazy)
    assert k == 1.0 and q["calibrated"] is False and "outside" in q["reason"]


def test_calibration_needs_recorded_emissions():
    ms = months_from_physics()
    with pytest.raises(ScenarioError):
        SC.calibrate([SC.MonthState(m.period, m.plant, m.production_t, m.operating_hours, m.temp_c, m.renewable_share, None) for m in ms])
    with pytest.raises(ScenarioError):
        SC.calibrate([])


# ------------------------------------------------------------------------------------------ hand-computed effects
@pytest.fixture
def ms():
    return months_from_physics(1.0)


def totals(ms, **kw):
    return SC.run(ms, 1.0, Scenario(**kw))["totals"]


def test_baseline_scenario_changes_nothing(ms):
    r = SC.compare(ms, 1.0, [Scenario()])["scenarios"][0]
    assert r["delta_regulated_kg"] == pytest.approx(0, abs=1e-6) and r["delta_regulated_pct"] == pytest.approx(0, abs=1e-9)
    assert Scenario().is_baseline() and not Scenario(eff_elec=0.1).is_baseline()


def test_full_renewable_supply_removes_scope_2_and_nothing_else(ms):
    base, full = totals(ms), totals(ms, renewable_share_set=1.0)
    assert full["electricity_kg"] == pytest.approx(0, abs=1e-9)
    assert full["fuel_kg"] == pytest.approx(base["fuel_kg"]) and full["process_kg"] == pytest.approx(base["process_kg"])
    assert full["electricity_kwh"] == pytest.approx(base["electricity_kwh"])               # same energy used, just cleaner


def test_adding_renewable_share_scales_electricity_emissions_by_the_remaining_share(ms):
    base, plus = totals(ms), totals(ms, renewable_share_add=0.3)                           # baseline share 0.1 -> 0.4
    assert plus["electricity_kg"] == pytest.approx(base["electricity_kg"] * (1 - 0.4) / (1 - 0.1), rel=1e-9)


def test_electricity_efficiency_cuts_kwh_by_exactly_that_fraction(ms):
    base, eff = totals(ms), totals(ms, eff_elec=0.10)
    assert eff["electricity_kwh"] == pytest.approx(base["electricity_kwh"] * 0.9, rel=1e-12)
    assert eff["fuel_gj"] == pytest.approx(base["fuel_gj"])


def test_fuel_efficiency_and_process_optimisation_are_exact_fractions(ms):
    base = totals(ms)
    assert totals(ms, eff_fuel=0.2)["fuel_gj"] == pytest.approx(base["fuel_gj"] * 0.8, rel=1e-12)
    assert totals(ms, process_opt=0.25)["process_kg"] == pytest.approx(base["process_kg"] * 0.75, rel=1e-12)


def test_fuel_switch_changes_only_the_emission_factor(ms):
    base = totals(ms)
    for to in ("natural_gas", "biomass", "diesel"):
        t = totals(ms, fuel_type=to)
        assert t["fuel_kg"] == pytest.approx(base["fuel_kg"] * S.FUEL_FACTORS[to] / S.FUEL_FACTORS["coal"], rel=1e-9)
        assert t["fuel_gj"] == pytest.approx(base["fuel_gj"])


def test_grid_decarbonisation_scales_scope_2_linearly(ms):
    base, half = totals(ms), totals(ms, grid_factor=0.4)                                   # 0.8 -> 0.4
    assert half["electricity_kg"] == pytest.approx(base["electricity_kg"] / 2, rel=1e-9)
    assert totals(ms, grid_factor=0.0)["electricity_kg"] == pytest.approx(0, abs=1e-9)


def test_levers_compose_multiplicatively_not_additively(ms):
    base, both = totals(ms), totals(ms, renewable_share_add=0.3, eff_elec=0.1)
    assert both["electricity_kg"] == pytest.approx(base["electricity_kg"] * (1 - 0.4) / (1 - 0.1) * 0.9, rel=1e-9)


def test_more_production_means_more_emissions_but_cannot_exceed_nameplate(ms):
    up = SC.run(ms, 1.0, Scenario(production_change_pct=60))
    assert up["totals"]["regulated"] > totals(ms)["regulated"]
    assert all(r["production_t"] <= 1000 + 1e-9 for r in up["monthly"])                    # capacity_t = 1000
    down = SC.run(ms, 1.0, Scenario(production_change_pct=-30))
    assert down["totals"]["production_t"] == pytest.approx(totals(ms)["production_t"] * 0.7, rel=1e-12)


def test_a_hotter_climate_raises_cooling_electricity_only_above_the_threshold():
    p = plant()
    cold = [SC.MonthState("2025-01", p, 500, 600, 5.0, 0.0, None)]
    hot = [SC.MonthState("2025-07", p, 500, 600, 30.0, 0.0, None)]
    assert SC.run(cold, 1.0, Scenario(temp_offset_c=3))["totals"]["electricity_kwh"] == pytest.approx(SC.run(cold, 1.0)["totals"]["electricity_kwh"])     # 8 C still below 26
    assert SC.run(hot, 1.0, Scenario(temp_offset_c=3))["totals"]["electricity_kwh"] > SC.run(hot, 1.0)["totals"]["electricity_kwh"]


def test_management_and_automation_follow_the_physics(ms):
    base = totals(ms)
    assert totals(ms, mgmt_set=1.0)["regulated"] < base["regulated"] < totals(ms, mgmt_set=0.0)["regulated"]
    assert totals(ms, automation_add=0.4)["electricity_kwh"] < base["electricity_kwh"]
    assert totals(ms, automation_add=0.9)["regulated"] == pytest.approx(totals(ms, automation_set=1.0)["regulated"])        # capped at 1.0 (0.3 + 0.9 > 1)


def test_set_overrides_beat_add_where_both_are_given(ms):
    assert totals(ms, renewable_share_set=0.5, renewable_share_add=0.2)["electricity_kg"] == pytest.approx(totals(ms, renewable_share_set=0.7)["electricity_kg"])


def test_scenarios_never_mutate_the_baseline(ms):
    before = [(m.production_t, m.renewable_share) for m in ms]
    SC.run(ms, 1.0, Scenario(production_change_pct=40, renewable_share_set=1.0))
    assert before == [(m.production_t, m.renewable_share) for m in ms]


def test_random_scenarios_obey_monotonic_invariants(ms):
    """Any lever that should only help must never raise emissions, for arbitrary combinations (sampled)."""
    rng = np.random.default_rng(0)
    for _ in range(60):
        kw = dict(renewable_share_add=float(rng.uniform(0, .6)), eff_elec=float(rng.uniform(0, .3)), eff_fuel=float(rng.uniform(0, .3)),
                  process_opt=float(rng.uniform(0, .3)), automation_add=float(rng.uniform(0, .5)), mgmt_add=float(rng.uniform(0, .5)))
        assert totals(ms, **kw)["regulated"] <= totals(ms)["regulated"] + 1e-6
        worse = {**kw, "eff_elec": min(0.5, kw["eff_elec"] + 0.1)}
        assert totals(ms, **worse)["regulated"] <= totals(ms, **kw)["regulated"] + 1e-9           # more of one good lever never hurts


def test_compare_projects_the_recorded_total_by_the_twins_percentage():
    ms = months_from_physics(1.25)
    k, _ = SC.calibrate(ms)
    r = SC.compare(ms, k, [Scenario(label="PPA", renewable_share_set=1.0)])
    s = r["scenarios"][0]
    assert r["recorded_regulated_kg"] == pytest.approx(sum(m.actual_regulated_kg for m in ms))
    assert s["projected_actual_regulated_kg"] == pytest.approx(r["recorded_regulated_kg"] * (1 + s["delta_regulated_pct"] / 100))
    assert s["delta_regulated_kg"] < 0 and s["label"] == "PPA" and s["scenario"] == {"renewable_share_set": 1.0}


# ------------------------------------------------------------------------------------ truth: forecasting adoption
@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("twin") / "lab.db")
    SO.build(path, plants=60, months=48, seed=12, admin_password=PW)
    return path


def test_twin_forecasts_the_year_after_a_renewable_adoption_far_better_than_persistence(lab):
    """Calibrate on the 12 months BEFORE a plant's renewable agreement; forecast the 12 months AFTER, using the post-period's own
    production, hours and weather and its new renewable share. Compared with the recorded outcome and with 'nothing changes'."""
    conn = connect(lab)
    tw, naive = [], []
    for r in conn.execute("SELECT est_id, adoption_period FROM Sim_Plant_Truth WHERE treated = 1"):
        est, ad = r["est_id"], r["adoption_period"]
        pre = [x[0] for x in conn.execute("SELECT period FROM Ops_Period WHERE est_id=? AND period<? ORDER BY period DESC LIMIT 12", (est, ad))]
        post = [x[0] for x in conn.execute("SELECT period FROM Ops_Period WHERE est_id=? AND period>=? ORDER BY period LIMIT 12", (est, ad))]
        if len(pre) < 12 or len(post) < 12:
            continue
        ms_pre, k, q = T.build_twin(conn, est, 12, end_period=pre[0])
        ms_post = T.baseline_months(conn, est, 12, end_period=post[-1])
        actual = sum(m.actual_regulated_kg for m in ms_post)
        tw.append(abs(SC.regulated_total(ms_post, k) / actual - 1))
        naive.append(abs(sum(m.actual_regulated_kg for m in ms_pre) / actual - 1))
    assert len(tw) >= 10
    assert np.median(tw) < 0.03 and np.percentile(tw, 90) < 0.08
    assert np.median(tw) < 0.25 * np.median(naive)


def test_twin_scenario_for_adopters_matches_the_known_true_effect(lab):
    """The simulator's treatment changes only scope-2 accounting. The twin's predicted effect of adding the same renewable delta
    to the plant's pre-adoption year must equal what that arithmetic gives on the plant's own recorded activity."""
    conn = connect(lab)
    checked = 0
    for r in conn.execute("SELECT est_id, adoption_period, renewable_delta FROM Sim_Plant_Truth WHERE treated = 1"):
        est = r["est_id"]
        pre = [x[0] for x in conn.execute("SELECT period FROM Ops_Period WHERE est_id=? AND period<? ORDER BY period DESC LIMIT 12", (est, r["adoption_period"]))]
        if len(pre) < 12:
            continue
        ms, k, _ = T.build_twin(conn, est, 12, end_period=pre[0])
        res = SC.compare(ms, k, [Scenario(renewable_share_add=r["renewable_delta"])])["scenarios"][0]
        elec_kg = sum(row["electricity_kg"] for row in SC.run(ms, k)["monthly"])
        shares = np.array([m.renewable_share for m in ms])
        truth = -sum(x["electricity_kg"] * (min(1, s + r["renewable_delta"]) - s) / (1 - s) for x, s in zip(SC.run(ms, k)["monthly"], shares) if s < 1)
        assert res["delta_regulated_kg"] == pytest.approx(truth, rel=1e-9)
        checked += 1
    assert checked >= 10


# -------------------------------------------------------------------------------------------------- loader
def test_loader_refuses_without_a_profile_or_enough_months(lab):
    conn = connect(lab)
    from app.services.establishments import create_establishment
    est = create_establishment(conn, "No Data Works", "steel", "Udupi")
    with pytest.raises(T.TwinUnavailable, match="profile"):
        T.build_twin(conn, est)
    some = conn.execute("SELECT est_id FROM Ops_Period LIMIT 1").fetchone()[0]
    first = conn.execute("SELECT MIN(period) FROM Ops_Period WHERE est_id=?", (some,)).fetchone()[0]
    with pytest.raises(T.TwinUnavailable, match="at least"):
        T.build_twin(conn, some, 12, end_period=first)                                       # only one month on or before the first


def test_loader_respects_the_end_period_and_returns_chronological_months(lab):
    conn = connect(lab)
    est = conn.execute("SELECT est_id FROM Ops_Period LIMIT 1").fetchone()[0]
    ms = T.baseline_months(conn, est, 12, end_period="2024-06")
    assert len(ms) == 12 and ms[-1].period <= "2024-06" and [m.period for m in ms] == sorted(m.period for m in ms)


def test_what_if_bundles_quality_and_plant_facts(lab):
    conn = connect(lab)
    est = conn.execute("SELECT est_id FROM Ops_Period LIMIT 1").fetchone()[0]
    r = T.what_if(conn, est, [Scenario(label="a", renewable_share_set=0.8)])
    assert r["quality"]["calibrated"] and r["quality"]["monthly_rms_error_pct"] < 10
    assert {"sector", "fuel_type", "capacity_t", "renewable_share"} <= set(r["plant"]) and len(r["baseline_periods"]) == 2


def test_additions_that_overshoot_are_capped_not_rejected(ms):
    assert totals(ms, renewable_share_add=1.0)["electricity_kg"] == pytest.approx(0, abs=1e-9)             # 0.1 + 1.0 -> capped at 1.0
    assert totals(ms, mgmt_add=1.0)["regulated"] == pytest.approx(totals(ms, mgmt_set=1.0)["regulated"])


def test_hours_change_is_capped_at_the_physical_maximum():
    p = plant()
    m = [SC.MonthState("2025-01", p, 500, 700, 20.0, 0.0, None)]
    capped = SC.run(m, 1.0, Scenario(hours_change_pct=30))["totals"]["electricity_kwh"]
    at_max = SC.run([SC.MonthState("2025-01", p, 500, S.HOURS_MAX, 20.0, 0.0, None)], 1.0)["totals"]["electricity_kwh"]
    assert capped == pytest.approx(at_max)                                                                  # 700 * 1.3 = 910 -> capped at 744


def test_percentage_is_relative_to_the_baseline_twin_by_hand(ms):
    base = SC.run(ms, 1.0)["totals"]
    r = SC.compare(ms, 1.0, [Scenario(renewable_share_set=1.0)])["scenarios"][0]
    assert r["delta_regulated_pct"] == pytest.approx(-base["electricity_kg"] / base["regulated"] * 100.0, rel=1e-9)
    assert r["delta_regulated_kg"] == pytest.approx(-base["electricity_kg"], rel=1e-9)


def test_projection_is_applied_to_the_recorded_total_not_the_twins():
    ms = months_from_physics(1.25)                       # recorded emissions are 25% above physics...
    r = SC.compare(ms, 1.0, [Scenario(eff_elec=0.2)])    # ...and we deliberately use an UNcalibrated k, so twin total != recorded
    s = r["scenarios"][0]
    assert abs(r["baseline"]["totals"]["regulated"] - r["recorded_regulated_kg"]) > 1000
    assert s["projected_actual_regulated_kg"] == pytest.approx(r["recorded_regulated_kg"] * (1 + s["delta_regulated_pct"] / 100), rel=1e-12)
    assert s["projected_actual_regulated_kg"] != pytest.approx(s["totals"]["regulated"], rel=1e-3)


def test_monthly_error_reflects_real_month_to_month_noise():
    ms = months_from_physics(1.0)
    noisy = [SC.MonthState(m.period, m.plant, m.production_t, m.operating_hours, m.temp_c, m.renewable_share, m.actual_regulated_kg * (1.05 if i % 2 else 0.95))
             for i, m in enumerate(ms)]
    _, q = SC.calibrate(noisy)
    assert 3.0 < q["monthly_rms_error_pct"] < 7.0
