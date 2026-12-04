"""Database side of the digital twin: load a plant's baseline months, calibrate, and answer what-if questions."""
from ..twin import scenario as SC
from ..twin.accounting import Activity, emissions
from . import ops

BASELINE_MONTHS = 12
MIN_MONTHS = 6
DEFAULT_TEMP_C = 25.0            # the twin's stand-in when a month has no recorded temperature (same as the intelligence engine)


class TwinUnavailable(Exception):
    """There is not enough data to build a twin; the message says why."""


def baseline_months(conn, est_id, months=BASELINE_MONTHS, end_period=None):
    prof = ops.get_profile(conn, est_id)
    if prof is None:
        raise TwinUnavailable("Create the plant profile first.")
    sql, args = "SELECT * FROM Ops_Period WHERE est_id = ?", [est_id]
    if end_period:
        sql, args = sql + " AND period <= ?", args + [end_period]
    rows = conn.execute(sql + " ORDER BY period DESC LIMIT ?", args + [int(months)]).fetchall()[::-1]
    if len(rows) < MIN_MONTHS:
        raise TwinUnavailable(f"Only {len(rows)} recorded month(s); at least {MIN_MONTHS} are needed to calibrate a twin.")
    out = []
    for r in rows:
        plant = ops.plant_for(prof, prof["est_type"], r["period"])
        act = Activity(r["production_t"], r["electricity_kwh"], r["renewable_share"], r["fuel_gj"], r["raw_material_t"], r["waste_t"])
        out.append(SC.MonthState(period=r["period"], plant=plant, production_t=r["production_t"], operating_hours=r["operating_hours"],
                                 temp_c=DEFAULT_TEMP_C if r["avg_temp_c"] is None else r["avg_temp_c"], renewable_share=r["renewable_share"],
                                 actual_regulated_kg=emissions(act, plant).regulated))
    return out


def build_twin(conn, est_id, months=BASELINE_MONTHS, end_period=None):
    """(months, k, quality) for one plant."""
    ms = baseline_months(conn, est_id, months, end_period)
    k, quality = SC.calibrate(ms)
    return ms, k, quality


def what_if(conn, est_id, scenarios, months=BASELINE_MONTHS):
    ms, k, quality = build_twin(conn, est_id, months)
    res = SC.compare(ms, k, scenarios)
    res.update(est_id=est_id, quality=quality, baseline_periods=[ms[0].period, ms[-1].period],
               plant={"sector": ms[-1].plant.sector, "fuel_type": ms[-1].plant.fuel_type, "grid_factor": ms[-1].plant.grid_factor,
                      "capacity_t": ms[-1].plant.capacity_t, "automation": ms[-1].plant.automation, "mgmt_score": ms[-1].plant.mgmt_score,
                      "age_years": ms[-1].plant.age_years, "renewable_share": sum(m.renewable_share for m in ms) / len(ms)})
    return res
