import dataclasses
import math

import numpy as np
import pytest

from app.twin import specs as S
from app.twin.accounting import (Activity, Drivers, Effects, Plant, emissions, expected_activity,
                                 expected_emissions, intensity_multiplier)

STEEL = Plant(sector="steel", fuel_type="coal", grid_factor=0.8, capacity_t=1000, age_years=0, mgmt_score=1.0, automation=0.0)


# ------------------------------------------------------------------ measurement: activity -> emissions
def test_hand_computed_breakdown():
    """steel: 450,000 kWh at 75% non-renewable x 0.8 kg/kWh; 16,000 GJ coal x 94.6; 1000 t x 300 kg/t; 1600 t x 120; 50 t x 450."""
    b = emissions(Activity(1000, 450_000, 0.25, 16_000, 1600, 50), STEEL)
    assert b.electricity_kg == pytest.approx(270_000)
    assert b.fuel_kg == pytest.approx(1_513_600)
    assert b.process_kg == pytest.approx(300_000)
    assert b.material_kg == pytest.approx(192_000)
    assert b.waste_kg == pytest.approx(22_500)
    assert b.scope1 == pytest.approx(1_813_600) and b.scope2 == pytest.approx(270_000) and b.scope3 == pytest.approx(214_500)
    assert b.regulated == pytest.approx(2_083_600) and b.total == pytest.approx(2_298_100)


def test_scope_definitions_hold_for_any_input():
    rnd = np.random.default_rng(0)
    for _ in range(200):
        a = Activity(*rnd.uniform(0, 5000, 2), rnd.uniform(0, 1), *rnd.uniform(0, 9000, 3))
        b = emissions(a, Plant(sector=str(rnd.choice(list(S.SECTORS))), fuel_type=str(rnd.choice(list(S.FUEL_FACTORS)))))
        assert b.regulated == pytest.approx(b.scope1 + b.scope2) and b.total == pytest.approx(b.regulated + b.scope3)
        assert b.total == pytest.approx(b.electricity_kg + b.fuel_kg + b.process_kg + b.material_kg + b.waste_kg)
        assert all(v >= 0 and math.isfinite(v) for v in b.as_dict().values())


def test_fully_renewable_electricity_has_no_scope2_and_changes_nothing_else():
    a = Activity(1000, 450_000, 0.0, 16_000, 1600, 50)
    base, green = emissions(a, STEEL), emissions(dataclasses.replace(a, renewable_share=1.0), STEEL)
    assert green.scope2 == 0 and base.scope2 > 0
    assert (green.fuel_kg, green.process_kg, green.scope3) == (base.fuel_kg, base.process_kg, base.scope3)


def test_no_activity_no_emissions():
    assert emissions(Activity(0, 0, 0, 0, 0, 0), STEEL).total == 0


def test_fuel_factor_ordering_and_process_overrides():
    a = Activity(100, 0, 0, 1000, 0, 0)
    kg = {f: emissions(a, Plant(fuel_type=f)).fuel_kg for f in S.FUEL_FACTORS}
    assert kg["biomass"] < kg["natural_gas"] < kg["diesel"] < kg["coal"]
    assert emissions(a, Plant(sector="cement")).process_kg == 100 * 520
    assert emissions(a, Plant(sector="cement", process_kg_per_t=400.0)).process_kg == 100 * 400
    assert emissions(a, Plant(sector="cement"), process_opt=0.25).process_kg == pytest.approx(100 * 520 * 0.75)


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf"), "x", None])
def test_bad_activity_values_rejected(bad):
    for pos in range(6):
        vals = [1.0, 1.0, 0.5, 1.0, 1.0, 1.0]
        vals[pos] = bad
        with pytest.raises((ValueError, TypeError)):
            Activity(*vals)


def test_other_input_validation():
    with pytest.raises(ValueError):
        Activity(1, 1, 1.01, 1, 1, 1)                               # share above 1
    with pytest.raises(ValueError, match="fuel_type"):
        Plant(fuel_type="uranium")
    for kw in (dict(capacity_t=0), dict(mgmt_score=1.2), dict(automation=-0.1), dict(grid_factor=-1), dict(age_years=500)):
        with pytest.raises(ValueError):
            Plant(**kw)
    for kw in (dict(operating_hours=745), dict(production_t=-1), dict(temp_c=500), dict(intensity_extra=0)):
        with pytest.raises(ValueError):
            Drivers(**{"production_t": 1, "operating_hours": 1, **kw})
    with pytest.raises(ValueError):
        Effects(eff_elec=0.96)
    with pytest.raises(ValueError):
        emissions(Activity(1, 1, 0, 1, 1, 1), STEEL, process_opt=2)


def test_models_are_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        STEEL.grid_factor = 0.1
    with pytest.raises(dataclasses.FrozenInstanceError):
        Activity(1, 1, 0, 1, 1, 1).fuel_gj = 5


# ------------------------------------------------------------------ physics: drivers -> activity
def test_forward_model_hand_numbers():
    """capacity = production = 1000 t (no partial-load penalty), 720 h, 20 C (no cooling), new plant, best management.
    process electricity 1000x450x0.88 = 396,000; base load 0.025 x (1000x450/720 = 625 kW) x 720 h = 11,250."""
    act = expected_activity(Drivers(1000, 720, 20), STEEL)
    assert act.electricity_kwh == pytest.approx(396_000 + 11_250)
    assert act.fuel_gj == pytest.approx(1000 * 16 * 0.88)
    assert act.raw_material_t == pytest.approx(1600) and act.waste_t == pytest.approx(50)


def test_partial_load_penalty_raises_specific_energy():
    base = dataclasses.replace(STEEL, automation=0.0)
    full = expected_activity(Drivers(1000, 0, 20), base)
    half = expected_activity(Drivers(500, 0, 20), base)            # hours 0 isolates the process term
    assert half.electricity_kwh / 500 == pytest.approx(full.electricity_kwh / 1000 * (1 + 0.35 * 0.25))
    assert half.fuel_gj / 500 == pytest.approx(full.fuel_gj / 1000 * (1 + 0.20 * 0.25))


def test_age_and_management_effects_are_exact():
    d = Drivers(1000, 0, 20)
    old = expected_activity(d, dataclasses.replace(STEEL, age_years=20))
    new = expected_activity(d, STEEL)
    assert old.electricity_kwh / new.electricity_kwh == pytest.approx(1 + 0.012 * 20)
    careless = expected_activity(d, dataclasses.replace(STEEL, mgmt_score=0.0))
    assert careless.electricity_kwh / new.electricity_kwh == pytest.approx(1.12 / 0.88)
    assert intensity_multiplier(dataclasses.replace(STEEL, age_years=10, mgmt_score=0.5)) == pytest.approx(1.12 * 1.0)


def test_cooling_load_only_above_the_threshold():
    cool = lambda t: expected_activity(Drivers(1000, 0, t), STEEL).electricity_kwh
    assert cool(26) == cool(10) == cool(-5)
    assert cool(36) - cool(26) == pytest.approx(0.006 * 1000 * 450 * 10)


def test_automation_reduces_only_the_base_load():
    base = lambda a: expected_activity(Drivers(0, 720, 20), dataclasses.replace(STEEL, automation=a)).electricity_kwh
    assert base(1.0) == pytest.approx(base(0.0) * 0.7)


def test_scenario_levers_act_exactly_and_independently():
    d = Drivers(800, 600, 31)
    plain = expected_activity(d, STEEL)
    e = expected_activity(d, STEEL, Effects(renewable_share=0.4, eff_elec=0.10, eff_fuel=0.05))
    assert e.electricity_kwh == pytest.approx(plain.electricity_kwh * 0.90)
    assert e.fuel_gj == pytest.approx(plain.fuel_gj * 0.95)
    assert e.renewable_share == 0.4 and e.raw_material_t == plain.raw_material_t
    po = expected_emissions(d, STEEL, Effects(process_opt=0.5))
    assert po.process_kg == pytest.approx(expected_emissions(d, STEEL).process_kg * 0.5)


def test_hidden_plant_factor_scales_process_energy_not_base_or_cooling():
    d0, d1 = Drivers(1000, 0, 20), Drivers(1000, 0, 20, intensity_extra=1.5)
    assert expected_activity(d1, STEEL).fuel_gj == pytest.approx(expected_activity(d0, STEEL).fuel_gj * 1.5)
    idle0, idle1 = (expected_activity(Drivers(0, 720, 20, x), STEEL).electricity_kwh for x in (1.0, 1.5))
    assert idle0 == idle1


def test_expected_emissions_is_the_chain():
    d, fx = Drivers(700, 500, 33), Effects(renewable_share=0.2, process_opt=0.1)
    assert expected_emissions(d, STEEL, fx) == emissions(expected_activity(d, STEEL, fx), STEEL, 0.1)


# ------------------------------------------------------------------ properties
def random_world(rnd):
    plant = Plant(sector=str(rnd.choice(list(S.SECTORS))), fuel_type=str(rnd.choice(list(S.FUEL_FACTORS))),
                  grid_factor=float(rnd.uniform(0.3, 1.1)), capacity_t=float(rnd.uniform(100, 5000)),
                  age_years=float(rnd.uniform(0, 40)), mgmt_score=float(rnd.uniform()), automation=float(rnd.uniform()))
    return plant, Drivers(float(rnd.uniform(0, plant.capacity_t)), float(rnd.uniform(0, 744)), float(rnd.uniform(5, 45)))


def test_monotonic_properties_over_random_worlds():
    rnd = np.random.default_rng(7)
    for _ in range(300):
        plant, d = random_world(rnd)
        base = expected_emissions(d, plant).total
        more_prod = expected_emissions(Drivers(d.production_t * 1.2 + 1, d.operating_hours, d.temp_c), plant).total
        hotter = expected_emissions(Drivers(d.production_t, d.operating_hours, d.temp_c + 5), plant).total
        more_hours = expected_emissions(Drivers(d.production_t, min(744, d.operating_hours + 50), d.temp_c), plant).total
        assert more_prod >= base - 1e-6 and hotter >= base - 1e-9 and more_hours >= base - 1e-9
        for fx in (Effects(renewable_share=0.3), Effects(eff_elec=0.1), Effects(eff_fuel=0.1), Effects(process_opt=0.2)):
            assert expected_emissions(d, plant, fx).total <= base + 1e-9
        b = expected_emissions(d, plant)
        assert all(v >= 0 and math.isfinite(v) for v in b.as_dict().values())


# ------------------------------------------------------------------ sector sanity
@pytest.mark.parametrize("key", list(S.SECTORS))
def test_sector_intensity_is_in_a_plausible_band(key):
    plant = Plant(sector=key, fuel_type="coal" if key in ("steel", "cement") else "natural_gas", capacity_t=1000, age_years=8)
    b = expected_emissions(Drivers(800, 600, 25), plant)
    lo, hi = S.SECTORS[key].intensity_band
    assert lo <= b.regulated / 800 / 1000 <= hi


def test_sector_lookup_is_forgiving():
    assert S.sector_spec("Steel").key == "steel" and S.sector_spec("  CEMENT ").key == "cement"
    assert S.sector_spec("Electronics").key == "generic" and S.sector_spec(None).key == "generic"


def test_sectors_have_genuinely_different_emission_mixes():
    """The intelligence engine can only learn 'what causes emissions' if different sectors differ in cause."""
    share = {}
    for k in ("cement", "paper", "steel"):
        b = expected_emissions(Drivers(800, 600, 25), Plant(sector=k, fuel_type="natural_gas", capacity_t=1000, age_years=8))
        share[k] = (b.process_kg / b.total, b.electricity_kg / b.total, b.fuel_kg / b.total)
    assert share["cement"][0] > 0.3 > share["steel"][0] > share["paper"][0] == 0
    assert share["paper"][1] > share["cement"][1]
