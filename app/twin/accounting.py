"""Carbon accounting + digital-twin forward model. Pure functions, no database, no randomness.

Two directions, one engine:

  emissions(activity, plant)            MEASUREMENT  what an activity record emitted (activity x factor)
  expected_activity(drivers, plant)     PHYSICS      what activity to expect for given operating conditions
  expected_emissions(drivers, plant)    both, chained - the model the intelligence engine is judged against

Scopes follow the GHG Protocol convention:
  scope 1  fuel burned on site + process emissions
  scope 2  purchased electricity (market-based: renewable share has zero operational emissions)
  scope 3  upstream raw materials + waste disposal (reported, not part of the regulated total)
  regulated = scope 1 + scope 2   (this is what the credit system limits)
"""
import math
from dataclasses import asdict, dataclass

from . import specs as S


def _finite(name, v, lo=0.0, hi=None):
    v = float(v)
    if not math.isfinite(v) or v < lo or (hi is not None and v > hi):
        rng = f">= {lo}" + (f" and <= {hi}" if hi is not None else "")
        raise ValueError(f"{name} must be a finite number {rng} (got {v!r})")
    return v


@dataclass(frozen=True)
class Plant:
    """Static characteristics of an establishment."""
    sector: str = "generic"
    fuel_type: str = "natural_gas"
    grid_factor: float = S.DEFAULT_GRID_KG_PER_KWH
    capacity_t: float = 1000.0
    age_years: float = 10.0
    mgmt_score: float = 0.5
    automation: float = 0.3
    process_kg_per_t: float = None          # override of the sector default

    def __post_init__(self):
        if self.fuel_type not in S.FUEL_FACTORS:
            raise ValueError(f"fuel_type must be one of {sorted(S.FUEL_FACTORS)} (got {self.fuel_type!r})")
        _finite("grid_factor", self.grid_factor)
        _finite("capacity_t", self.capacity_t, lo=1e-9)
        _finite("age_years", self.age_years, hi=150)
        _finite("mgmt_score", self.mgmt_score, hi=1)
        _finite("automation", self.automation, hi=1)
        if self.process_kg_per_t is not None:
            _finite("process_kg_per_t", self.process_kg_per_t)

    @property
    def spec(self):
        return S.sector_spec(self.sector)


@dataclass(frozen=True)
class Activity:
    """What was consumed in a month (the data a company reports)."""
    production_t: float
    electricity_kwh: float
    renewable_share: float
    fuel_gj: float
    raw_material_t: float
    waste_t: float

    def __post_init__(self):
        for n in ("production_t", "electricity_kwh", "fuel_gj", "raw_material_t", "waste_t"):
            _finite(n, getattr(self, n))
        _finite("renewable_share", self.renewable_share, hi=1)


@dataclass(frozen=True)
class Drivers:
    """Operating conditions that determine consumption."""
    production_t: float
    operating_hours: float
    temp_c: float = 25.0
    intensity_extra: float = 1.0            # unmodelled plant-specific factor (1.0 for real plants; the simulator's hidden effects)

    def __post_init__(self):
        _finite("production_t", self.production_t)
        _finite("operating_hours", self.operating_hours, hi=S.HOURS_MAX)
        _finite("temp_c", self.temp_c, lo=-60, hi=70)
        _finite("intensity_extra", self.intensity_extra, lo=1e-6)


@dataclass(frozen=True)
class Effects:
    """Scenario levers. All zero = business as usual."""
    renewable_share: float = 0.0
    eff_elec: float = 0.0                   # fractional electricity saving
    eff_fuel: float = 0.0                   # fractional fuel saving
    process_opt: float = 0.0                # fractional process-emission saving

    def __post_init__(self):
        _finite("renewable_share", self.renewable_share, hi=1)
        for n in ("eff_elec", "eff_fuel", "process_opt"):
            _finite(n, getattr(self, n), hi=0.95)


@dataclass(frozen=True)
class Breakdown:
    electricity_kg: float
    fuel_kg: float
    process_kg: float
    material_kg: float
    waste_kg: float

    @property
    def scope1(self):
        return self.fuel_kg + self.process_kg

    @property
    def scope2(self):
        return self.electricity_kg

    @property
    def scope3(self):
        return self.material_kg + self.waste_kg

    @property
    def regulated(self):
        return self.scope1 + self.scope2

    @property
    def total(self):
        return self.regulated + self.scope3

    def as_dict(self):
        d = asdict(self)
        d.update(scope1=self.scope1, scope2=self.scope2, scope3=self.scope3, regulated=self.regulated, total=self.total)
        return d


# --------------------------------------------------------------------------- measurement
def emissions(activity, plant, process_opt=0.0):
    """Activity data -> kg CO2e by source. `process_opt` is a scenario lever (fractional process saving)."""
    _finite("process_opt", process_opt, hi=0.95)
    spec = plant.spec
    process_rate = spec.process_kg_per_t if plant.process_kg_per_t is None else plant.process_kg_per_t
    return Breakdown(
        electricity_kg=activity.electricity_kwh * (1 - activity.renewable_share) * plant.grid_factor,
        fuel_kg=activity.fuel_gj * S.FUEL_FACTORS[plant.fuel_type],
        process_kg=activity.production_t * process_rate * (1 - process_opt),
        material_kg=activity.raw_material_t * spec.material_kg_per_t,
        waste_kg=activity.waste_t * S.WASTE_KG_PER_T,
    )


# --------------------------------------------------------------------------- physics
def intensity_multiplier(plant):
    """How much more energy per tonne than a new, well-managed plant: ageing and management quality."""
    mgmt = S.MGMT_FACTOR_WORST + (S.MGMT_FACTOR_BEST - S.MGMT_FACTOR_WORST) * plant.mgmt_score
    return (1 + S.AGE_INTENSITY_PER_YEAR * plant.age_years) * mgmt


def expected_activity(drivers, plant, effects=Effects()):
    """Noise-free forward model: operating conditions -> activity.

    Electricity = process share (rises when the plant runs below capacity) + idle base load + cooling,
    all scaled by (1 - efficiency saving). Fuel follows production with the same partial-load penalty."""
    spec = plant.spec
    u = drivers.production_t / plant.capacity_t
    shortfall = (1 - min(u, 1.0)) ** 2
    intens = intensity_multiplier(plant) * drivers.intensity_extra

    process_elec = drivers.production_t * spec.elec_kwh_per_t * intens * (1 + S.PARTIAL_LOAD_ELEC * shortfall)
    full_power_kw = plant.capacity_t * spec.elec_kwh_per_t / 720.0
    base_elec = S.BASE_LOAD_SHARE * (1 - S.AUTOMATION_BASE_SAVING * plant.automation) * full_power_kw * drivers.operating_hours
    cooling = S.COOLING_COEFF * plant.capacity_t * spec.elec_kwh_per_t * max(0.0, drivers.temp_c - S.COOLING_THRESHOLD_C)
    electricity = (process_elec + base_elec + cooling) * (1 - effects.eff_elec)

    fuel = drivers.production_t * spec.fuel_gj_per_t * intens * (1 + S.PARTIAL_LOAD_FUEL * shortfall) * (1 - effects.eff_fuel)
    return Activity(
        production_t=drivers.production_t,
        electricity_kwh=electricity,
        renewable_share=effects.renewable_share,
        fuel_gj=fuel,
        raw_material_t=drivers.production_t * spec.material_t_per_t,
        waste_t=drivers.production_t * spec.waste_t_per_t * (1 + S.WASTE_AGE_PER_YEAR * plant.age_years),
    )


def expected_emissions(drivers, plant, effects=Effects()):
    return emissions(expected_activity(drivers, plant, effects), plant, effects.process_opt)
