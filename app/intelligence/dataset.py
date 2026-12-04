"""The panel dataset (plant x month) behind the Carbon Intelligence Engine.

Two feature sets, on purpose:

  drivers      operating CONDITIONS: production, utilisation, hours, temperature, season, renewable share, and the
               plant's static traits. This answers "how much should a plant like this emit, running like this?"
  consumption  drivers + the electricity and fuel actually burned. Emissions are then almost an accounting identity,
               so this set is only a sanity ceiling ("can the pipeline learn the identity?"), never the product.

Reads only observable tables. It never touches the Sim_* ground truth; that is used by evaluation code, kept apart.
The target is log(regulated emissions, scope 1+2): emissions are multiplicative in production and intensity.
"""
import math

import numpy as np
import pandas as pd

from ..services import ops
from ..twin import specs as S
from ..twin.accounting import Activity, emissions

SECTOR_KEYS = list(S.SECTORS)
FUEL_KEYS = list(S.FUEL_FACTORS)

STATIC = ["log_capacity", "age_years", "automation", "mgmt_score", "grid_factor"]
DYNAMIC = ["log_production", "utilization", "planned_utilization", "operating_hours", "avg_temp_c", "maintenance_flag",
           "renewable_share", "month_sin", "month_cos"]
ONE_HOT = [f"sector_{k}" for k in SECTOR_KEYS] + [f"fuel_{k}" for k in FUEL_KEYS]
CONSUMPTION = ["log_electricity", "log_fuel"]

FEATURE_SETS = {"drivers": DYNAMIC + STATIC + ONE_HOT, "consumption": DYNAMIC + STATIC + ONE_HOT + CONSUMPTION}
FORBIDDEN_IN_DRIVERS = ("electric", "fuel_gj", "log_fuel", "raw_material", "waste", "emission", "regulated", "total", "scope", "factual")


def build_panel(conn, est_ids=None):
    """One row per recorded plant-month with features, the target `y`, and the engine's emissions breakdown."""
    where, args = "", ()
    if est_ids is not None:
        est_ids = list(est_ids)
        where, args = f"WHERE o.est_id IN ({','.join('?' * len(est_ids))})", tuple(est_ids)
    raw = conn.execute(
        f"""SELECT o.*, p.capacity_t, p.commissioned_year, p.automation_level, p.mgmt_score, p.fuel_type, p.grid_factor,
                   p.process_kg_per_t, e.est_type
            FROM Ops_Period o JOIN Plant_Profile p ON p.est_id = o.est_id JOIN Establishment e ON e.est_id = o.est_id
            {where} ORDER BY o.period, o.est_id""", args).fetchall()
    if not raw:
        return pd.DataFrame()

    periods = sorted({r["period"] for r in raw})
    t_index = {p: i for i, p in enumerate(periods)}
    rows = []
    for r in raw:
        plant = ops.plant_for(r, r["est_type"], r["period"])
        b = emissions(Activity(r["production_t"], r["electricity_kwh"], r["renewable_share"], r["fuel_gj"], r["raw_material_t"], r["waste_t"]), plant)
        month = int(r["period"][5:7])
        row = {
            "est_id": r["est_id"], "period": r["period"], "t": t_index[r["period"]], "sector": plant.sector,
            "log_production": math.log1p(r["production_t"]), "utilization": r["production_t"] / r["capacity_t"],
            "planned_utilization": (r["planned_production_t"] / r["capacity_t"]) if r["planned_production_t"] is not None else np.nan,
            "operating_hours": r["operating_hours"], "avg_temp_c": r["avg_temp_c"] if r["avg_temp_c"] is not None else np.nan,
            "maintenance_flag": r["maintenance_flag"], "renewable_share": r["renewable_share"],
            "month_sin": math.sin(2 * math.pi * month / 12), "month_cos": math.cos(2 * math.pi * month / 12),
            "log_capacity": math.log(r["capacity_t"]), "age_years": plant.age_years, "automation": plant.automation,
            "mgmt_score": plant.mgmt_score, "grid_factor": plant.grid_factor,
            "log_electricity": math.log1p(r["electricity_kwh"]), "log_fuel": math.log1p(r["fuel_gj"]),
            # kept for baselines and reporting; NOT features
            "production_t": r["production_t"], "operating_hours_raw": r["operating_hours"], "capacity_t": r["capacity_t"],
            "fuel_type": plant.fuel_type, "regulated_kg": b.regulated, "total_kg": b.total,
            "electricity_kg": b.electricity_kg, "fuel_kg": b.fuel_kg, "process_kg": b.process_kg,
            "material_kg": b.material_kg, "waste_kg": b.waste_kg,
        }
        for k in SECTOR_KEYS:
            row[f"sector_{k}"] = int(plant.sector == k)
        for k in FUEL_KEYS:
            row[f"fuel_{k}"] = int(plant.fuel_type == k)
        rows.append(row)

    df = pd.DataFrame(rows)
    df = df[df.regulated_kg > 0].copy()                        # log needs a positive target; a month with no emissions teaches nothing
    df["y"] = np.log(df.regulated_kg)
    return df.reset_index(drop=True)


def features(df, feature_set="drivers"):
    return df[FEATURE_SETS[feature_set]]
