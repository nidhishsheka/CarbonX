"""The digital twin as a what-if engine. Pure functions, no database, no randomness.

A twin is only useful if it first reproduces the plant it claims to mirror, so the order is always:

  1. CALIBRATE   one number per plant, `k` (the Drivers.intensity_extra multiplier on energy use), is solved so the physics
                 forward model reproduces the plant's recorded emissions over its baseline months. It absorbs everything the
                 generic physics cannot know about THIS plant (old equipment, local practice, drift). Emissions from
                 non-energy process chemistry are not scaled by it.
  2. PROJECT     rerun the same months through the same physics with the scenario's changes applied (more renewables, a fuel
                 switch, +10% production, a 3 C hotter summer, ...). Seasonality and the plant's real production pattern
                 are kept because the baseline IS the plant's own recorded months.
  3. COMPARE     the scenario against the calibrated twin's own baseline run, so systematic calibration error cancels in
                 the difference; the percentage is then applied to the plant's recorded emissions.

`quality` reports how well step 1 reproduced the plant month by month, which is the honest error bar on everything after it.
"""
import math
from dataclasses import dataclass, replace
from typing import Optional

from scipy.optimize import brentq

from . import specs as S
from .accounting import Activity, Drivers, Effects, Plant, emissions, expected_activity

LEVERS = {   # name -> (low, high, unit, label), the legal range of each scenario knob (UI sliders read this)
    "renewable_share_set": (0.0, 1.0, "fraction", "Renewable electricity share (set to)"),
    "renewable_share_add": (0.0, 1.0, "fraction", "Renewable electricity share (add)"),
    "eff_elec": (0.0, 0.5, "fraction", "Electricity efficiency saving"),
    "eff_fuel": (0.0, 0.5, "fraction", "Fuel efficiency saving"),
    "process_opt": (0.0, 0.5, "fraction", "Process-emission reduction"),
    "automation_set": (0.0, 1.0, "0-1", "Automation level (set to)"),
    "automation_add": (0.0, 1.0, "0-1", "Automation level (add)"),
    "mgmt_set": (0.0, 1.0, "0-1", "Management score (set to)"),
    "mgmt_add": (0.0, 1.0, "0-1", "Management score (add)"),
    "grid_factor": (0.0, 2.0, "kg/kWh", "Grid carbon factor (set to)"),
    "production_change_pct": (-60.0, 60.0, "%", "Production change"),
    "hours_change_pct": (-60.0, 30.0, "%", "Operating hours change"),
    "temp_offset_c": (-10.0, 10.0, "deg C", "Temperature offset"),
}


class ScenarioError(ValueError):
    """The scenario asks for something impossible; the message says what."""


@dataclass(frozen=True)
class Scenario:
    label: str = "Scenario"
    renewable_share_set: Optional[float] = None
    renewable_share_add: float = 0.0
    eff_elec: float = 0.0
    eff_fuel: float = 0.0
    process_opt: float = 0.0
    fuel_type: Optional[str] = None
    automation_set: Optional[float] = None
    automation_add: float = 0.0
    mgmt_set: Optional[float] = None
    mgmt_add: float = 0.0
    grid_factor: Optional[float] = None
    production_change_pct: float = 0.0
    hours_change_pct: float = 0.0
    temp_offset_c: float = 0.0

    def __post_init__(self):
        for name, (lo, hi, _, label) in LEVERS.items():
            v = getattr(self, name)
            if v is None:
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ScenarioError(f"{name} must be a number")
            if not lo <= v <= hi:
                raise ScenarioError(f"{label} must be between {lo:g} and {hi:g} (got {v:g})")
        if self.fuel_type is not None and self.fuel_type not in S.FUEL_FACTORS:
            raise ScenarioError(f"fuel_type must be one of {sorted(S.FUEL_FACTORS)} (got {self.fuel_type!r})")

    @classmethod
    def from_dict(cls, d):
        if not isinstance(d, dict):
            raise ScenarioError("a scenario must be an object")
        allowed = {f for f in cls.__dataclass_fields__}
        unknown = sorted(set(d) - allowed)
        if unknown:
            raise ScenarioError(f"unknown scenario field(s): {', '.join(unknown)}")
        return cls(**d)

    def is_baseline(self):
        return self == Scenario(label=self.label)


@dataclass(frozen=True)
class MonthState:
    """One baseline month: the plant's traits at that time, its operating conditions, and what it actually emitted."""
    period: str
    plant: Plant
    production_t: float
    operating_hours: float
    temp_c: float
    renewable_share: float
    actual_regulated_kg: Optional[float] = None


def _plant_for(plant, sc):
    kw = {}
    if sc.fuel_type is not None:
        kw["fuel_type"] = sc.fuel_type
    if sc.grid_factor is not None:
        kw["grid_factor"] = sc.grid_factor
    auto = plant.automation if sc.automation_set is None else sc.automation_set
    mgmt = plant.mgmt_score if sc.mgmt_set is None else sc.mgmt_set
    kw["automation"] = min(1.0, auto + sc.automation_add)
    kw["mgmt_score"] = min(1.0, mgmt + sc.mgmt_add)
    return replace(plant, **kw)


def _month(m, sc, k):
    plant = _plant_for(m.plant, sc)
    prod = m.production_t * (1 + sc.production_change_pct / 100.0)
    prod = min(prod, max(m.production_t, plant.capacity_t)) if sc.production_change_pct > 0 else prod       # growth cannot exceed nameplate
    hours = min(S.HOURS_MAX, m.operating_hours * (1 + sc.hours_change_pct / 100.0))
    temp = min(70.0, max(-60.0, m.temp_c + sc.temp_offset_c))
    base_share = m.renewable_share if sc.renewable_share_set is None else sc.renewable_share_set
    effects = Effects(renewable_share=min(1.0, base_share + sc.renewable_share_add), eff_elec=sc.eff_elec, eff_fuel=sc.eff_fuel, process_opt=sc.process_opt)
    act = expected_activity(Drivers(max(prod, 0.0), hours, temp, intensity_extra=k), plant, effects)
    return act, emissions(act, plant, effects.process_opt)


def run(months, k, scenario=None):
    """Monthly results and annual totals for the baseline months under a scenario (None = business as usual)."""
    sc = scenario or Scenario()
    rows, tot = [], {}
    for m in months:
        act, b = _month(m, sc, k)
        d = b.as_dict()
        rows.append({"period": m.period, "production_t": act.production_t, "electricity_kwh": act.electricity_kwh, "fuel_gj": act.fuel_gj, **d})
        for key, v in {**d, "electricity_kwh": act.electricity_kwh, "fuel_gj": act.fuel_gj, "production_t": act.production_t}.items():
            tot[key] = tot.get(key, 0.0) + v
    tot["intensity_kg_per_t"] = tot["regulated"] / tot["production_t"] if tot["production_t"] > 0 else None
    return {"monthly": rows, "totals": tot}


def regulated_total(months, k, scenario=None):
    """Annual regulated emissions only (the number optimisers call thousands of times)."""
    sc = scenario or Scenario()
    return sum(_month(m, sc, k)[1].regulated for m in months)


def calibrate(months, lo=0.2, hi=5.0):
    """Solve k so the twin's regulated total over the baseline months equals the recorded total.
    Returns (k, quality). Needs recorded emissions on every month. If no k in [lo, hi] can match (the plant is far outside
    anything the physics can produce), returns k=1 and says so rather than pretending."""
    if not months or any(m.actual_regulated_kg is None for m in months):
        raise ScenarioError("calibration needs recorded emissions for every baseline month")
    actual = sum(m.actual_regulated_kg for m in months)
    f = lambda k: regulated_total(months, k) - actual
    if actual <= 0:
        return 1.0, {"calibrated": False, "reason": "no recorded emissions to calibrate against", "k": 1.0, "months": len(months)}
    flo, fhi = f(lo), f(hi)
    if flo > 0 or fhi < 0:
        return 1.0, {"calibrated": False, "reason": "the recorded emissions are outside what the physics can produce for this plant, even after scaling", "k": 1.0, "months": len(months)}
    k = brentq(f, lo, hi, xtol=1e-12, rtol=1e-12) if flo * fhi < 0 else (lo if flo == 0 else hi)
    errs = []
    for m in months:
        pred = _month(m, Scenario(), k)[1].regulated
        if m.actual_regulated_kg > 0 and pred > 0:
            errs.append(math.log(pred / m.actual_regulated_kg))
    n = len(errs)
    rms = math.sqrt(sum(e * e for e in errs) / n) if n else float("nan")
    return k, {"calibrated": True, "k": k, "months": len(months), "monthly_rms_error_pct": (math.exp(rms) - 1) * 100.0}


def compare(months, k, scenarios):
    """Baseline run plus each scenario, with the differences that matter. Deltas are scenario-twin minus baseline-twin."""
    base = run(months, k)
    actual = sum(m.actual_regulated_kg for m in months) if all(m.actual_regulated_kg is not None for m in months) else None
    out = []
    for sc in scenarios:
        r = run(months, k, sc)
        d_reg = r["totals"]["regulated"] - base["totals"]["regulated"]
        pct = d_reg / base["totals"]["regulated"] * 100.0 if base["totals"]["regulated"] else 0.0
        entry = {"label": sc.label, "scenario": {n: getattr(sc, n) for n in sc.__dataclass_fields__ if n != "label" and getattr(sc, n) not in (None, 0, 0.0)},
                 "totals": r["totals"], "monthly": r["monthly"], "delta_regulated_kg": d_reg, "delta_regulated_pct": pct,
                 "delta_total_kg": r["totals"]["total"] - base["totals"]["total"],
                 "delta_electricity_kwh": r["totals"]["electricity_kwh"] - base["totals"]["electricity_kwh"],
                 "delta_fuel_gj": r["totals"]["fuel_gj"] - base["totals"]["fuel_gj"]}
        if actual is not None:
            entry["projected_actual_regulated_kg"] = actual * (1 + pct / 100.0)
        out.append(entry)
    return {"baseline": base, "recorded_regulated_kg": actual, "scenarios": out}
