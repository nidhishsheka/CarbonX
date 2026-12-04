"""Operational data: validated reads and writes, and the bridge to the accounting engine.

Emissions are never stored; they are computed here from the stored activity by app/twin/accounting.py."""
import math
import re
from .. import dialect

from ..twin import specs as S
from ..twin.accounting import Activity, Plant, emissions

PERIOD = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])$")
FUEL_TYPES = tuple(S.FUEL_FACTORS)


class OpsError(ValueError):
    pass


def _num(data, key, lo=0.0, hi=None, required=True, default=None):
    raw = data.get(key)
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        if required:
            raise OpsError(f"{key} is required")
        return default
    try:
        v = float(raw)
    except (TypeError, ValueError):
        raise OpsError(f"{key} must be a number")
    if not math.isfinite(v) or v < lo or (hi is not None and v > hi):
        raise OpsError(f"{key} must be between {lo:g} and {hi:g}" if hi is not None else f"{key} must be at least {lo:g}")
    return v


def parse_ops(data):
    """Raw form/JSON dict -> clean values. Raises OpsError with a message a user can act on."""
    period = str(data.get("period", "")).strip()
    if not PERIOD.match(period):
        raise OpsError("period must look like 2026-03 (YYYY-MM)")
    out = {
        "period": period,
        "production_t": _num(data, "production_t"),
        "operating_hours": _num(data, "operating_hours", hi=S.HOURS_MAX),
        "electricity_kwh": _num(data, "electricity_kwh"),
        "renewable_share": _num(data, "renewable_share", hi=1, required=False, default=0.0),
        "fuel_gj": _num(data, "fuel_gj"),
        "raw_material_t": _num(data, "raw_material_t", required=False, default=0.0),
        "waste_t": _num(data, "waste_t", required=False, default=0.0),
        "avg_temp_c": _num(data, "avg_temp_c", lo=-60, hi=70, required=False, default=None),
        "planned_production_t": _num(data, "planned_production_t", required=False, default=None),
        "maintenance_flag": 1 if str(data.get("maintenance_flag", "")).lower() in ("1", "true", "on", "yes") else 0,
    }
    return out


COLUMNS = ("production_t", "operating_hours", "electricity_kwh", "renewable_share", "fuel_gj", "raw_material_t", "waste_t",
           "avg_temp_c", "planned_production_t", "maintenance_flag")


def save_period(conn, est_id, data):
    """Validate and insert one month. Returns the ops_id. The caller commits."""
    v = parse_ops(data)
    try:
        ops_id = conn.execute(
            f"INSERT INTO Ops_Period (est_id, period, {', '.join(COLUMNS)}) VALUES (?, ?, {', '.join('?' * len(COLUMNS))})",
            (est_id, v["period"], *[v[c] for c in COLUMNS])).lastrowid
        from . import emission_calc
        emission_calc.sync(conn, est_id)                       # lineage record for the new month, in the same transaction
        return ops_id
    except dialect.IntegrityError as e:
        if "unique" in str(e).lower():
            raise OpsError(f"{v['period']} is already recorded for this establishment")
        raise OpsError(f"rejected by the database: {e}")


def save_profile(conn, est_id, data):
    """Create or replace the static plant characteristics. The caller commits."""
    fuel = str(data.get("fuel_type", "natural_gas")).strip()
    if fuel not in FUEL_TYPES:
        raise OpsError(f"fuel_type must be one of {', '.join(FUEL_TYPES)}")
    row = (est_id, _num(data, "capacity_t", lo=1e-9), int(_num(data, "commissioned_year", lo=1900, hi=2100)),
           _num(data, "automation_level", hi=1, required=False, default=0.3),
           _num(data, "mgmt_score", hi=1, required=False, default=0.5), fuel,
           _num(data, "grid_factor", required=False, default=S.DEFAULT_GRID_KG_PER_KWH),
           _num(data, "process_kg_per_t", required=False, default=None))
    conn.execute("""INSERT INTO Plant_Profile (est_id, capacity_t, commissioned_year, automation_level, mgmt_score,
                                               fuel_type, grid_factor, process_kg_per_t)
                    VALUES (?,?,?,?,?,?,?,?)
                    ON CONFLICT(est_id) DO UPDATE SET capacity_t=excluded.capacity_t, commissioned_year=excluded.commissioned_year,
                        automation_level=excluded.automation_level, mgmt_score=excluded.mgmt_score, fuel_type=excluded.fuel_type,
                        grid_factor=excluded.grid_factor, process_kg_per_t=excluded.process_kg_per_t""", row)


def age_at(commissioned_year, period):
    year, month = int(period[:4]), int(period[5:7])
    return max(0.0, year + (month - 1) / 12.0 - commissioned_year)


def plant_for(profile, est_type, period):
    """A Plant (static traits at a given month; age grows with time) from a Plant_Profile row."""
    return Plant(sector=S.sector_spec(est_type).key, fuel_type=profile["fuel_type"], grid_factor=profile["grid_factor"],
                 capacity_t=profile["capacity_t"], age_years=age_at(profile["commissioned_year"], period),
                 mgmt_score=profile["mgmt_score"], automation=profile["automation_level"],
                 process_kg_per_t=profile["process_kg_per_t"])


def get_profile(conn, est_id):
    return conn.execute(
        """SELECT p.*, e.est_type FROM Plant_Profile p JOIN Establishment e ON e.est_id = p.est_id WHERE p.est_id = ?""",
        (est_id,)).fetchone()


def periods_with_emissions(conn, est_id):
    """Every recorded month with its emissions breakdown from the accounting engine (empty if no plant profile)."""
    prof = get_profile(conn, est_id)
    if prof is None:
        return []
    out = []
    for r in conn.execute("SELECT * FROM Ops_Period WHERE est_id = ? ORDER BY period", (est_id,)):
        plant = plant_for(prof, prof["est_type"], r["period"])
        act = Activity(r["production_t"], r["electricity_kwh"], r["renewable_share"], r["fuel_gj"], r["raw_material_t"], r["waste_t"])
        row = dict(r)
        row["emissions"] = emissions(act, plant).as_dict()
        row["utilization"] = r["production_t"] / plant.capacity_t
        out.append(row)
    return out
