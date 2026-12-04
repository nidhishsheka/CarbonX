"""The emission calculation engine's public face: a validated payload in, an explained result out.

Used by POST /api/v1/calculate-emission and the /calculator page. All arithmetic is in app/twin/accounting.py;
this module only validates input and shapes the output."""
from ..twin import specs as S
from ..twin.accounting import (Activity, Drivers, Effects, Plant, emissions, expected_activity)


class CalcError(ValueError):
    pass


def _f(payload, key, default=None, required=False):
    raw = payload.get(key)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        if required:
            raise CalcError(f"{key} is required")
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        raise CalcError(f"{key} must be a number")


def _guard(fn, *args, **kwargs):
    """Engine validation errors become user-facing CalcErrors."""
    try:
        return fn(*args, **kwargs)
    except ValueError as e:
        raise CalcError(str(e))


def _plant(p):
    sector = str(p.get("sector", "generic")).strip().lower()
    if sector not in S.SECTORS:
        raise CalcError(f"sector must be one of {', '.join(S.SECTORS)}")
    return _guard(Plant, sector=sector, fuel_type=str(p.get("fuel_type", "natural_gas")).strip(),
                  grid_factor=_f(p, "grid_factor", S.DEFAULT_GRID_KG_PER_KWH), capacity_t=_f(p, "capacity_t", 1000.0),
                  age_years=_f(p, "age_years", 10.0), mgmt_score=_f(p, "mgmt_score", 0.5), automation=_f(p, "automation", 0.3),
                  process_kg_per_t=_f(p, "process_kg_per_t", None))


def _shape(mode, plant, activity, process_opt=0.0):
    b = emissions(activity, plant, process_opt)
    d = b.as_dict()
    total = b.total or 1.0
    return {
        "mode": mode, "sector": plant.sector,
        "activity": {"production_t": activity.production_t, "electricity_kwh": activity.electricity_kwh,
                     "renewable_share": activity.renewable_share, "fuel_gj": activity.fuel_gj,
                     "raw_material_t": activity.raw_material_t, "waste_t": activity.waste_t},
        "emissions": d,
        "shares": {k: d[k] / total for k in ("electricity_kg", "fuel_kg", "process_kg", "material_kg", "waste_kg")} if b.total else {},
        "regulated_per_tonne_kg": (b.regulated / activity.production_t) if activity.production_t > 0 else None,
        "units": "kg CO2e",
        "note": "Illustrative factors; replace with audited values before regulatory use.",
    }


def calculate(payload):
    mode = payload.get("mode")
    plant = _plant(payload)

    if mode == "activity":
        act = _guard(Activity, production_t=_f(payload, "production_t", 0.0), electricity_kwh=_f(payload, "electricity_kwh", required=True),
                     renewable_share=_f(payload, "renewable_share", 0.0), fuel_gj=_f(payload, "fuel_gj", required=True),
                     raw_material_t=_f(payload, "raw_material_t", 0.0), waste_t=_f(payload, "waste_t", 0.0))
        return _shape("activity", plant, act)

    if mode == "drivers":
        fx = payload.get("effects") or {}
        if not isinstance(fx, dict):
            raise CalcError("effects must be an object")
        effects = _guard(Effects, renewable_share=_f(fx, "renewable_share", 0.0), eff_elec=_f(fx, "eff_elec", 0.0),
                         eff_fuel=_f(fx, "eff_fuel", 0.0), process_opt=_f(fx, "process_opt", 0.0))
        drivers = _guard(Drivers, production_t=_f(payload, "production_t", required=True),
                         operating_hours=_f(payload, "operating_hours", required=True), temp_c=_f(payload, "temp_c", 25.0))
        scenario = _shape("drivers", plant, expected_activity(drivers, plant, effects), effects.process_opt)
        if effects != Effects():
            base = _shape("drivers", plant, expected_activity(drivers, plant), 0.0)
            reduction = base["emissions"]["total"] - scenario["emissions"]["total"]
            scenario["baseline"] = base["emissions"]
            scenario["reduction_kg"] = reduction
            scenario["reduction_pct"] = reduction / base["emissions"]["total"] if base["emissions"]["total"] else 0.0
        return scenario

    raise CalcError("mode must be 'activity' (emissions from what you consumed) or 'drivers' (expected emissions from operating conditions)")
