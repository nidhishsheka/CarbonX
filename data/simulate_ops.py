"""Factory simulator WITH GROUND TRUTH: a synthetic population of plants whose real cause-and-effect structure is known.

    python3 data/simulate_ops.py --out cc_lab.db --plants 120 --months 48 --seed 1
    python3 data/simulate_ops.py --hidden-confounding 0.8      # an unobserved factor biases naive AND matched estimates
    python3 data/simulate_ops.py --pretrend-violation 1        # treated plants were already improving: breaks difference-in-differences
    python3 data/simulate_ops.py --degraded 8                  # 8 plants quietly waste 12-30% more energy than their conditions explain

Why this exists. Real plants tell you what happened, never what would have happened otherwise. Here the generator
also records the counterfactual, so later phases can be graded:
  * do SHAP values recover the true contribution of each driver?
  * does propensity matching / difference-in-differences / a causal forest recover the planted treatment effect?
  * does the optimiser find the true best set of interventions?
  * do LSTM / GRU models beat a linear baseline on a known data-generating process?

The story it tells (a structural causal model):
  Observed plant traits (age, management quality, size, base utilisation) drive BOTH
    - how energy-hungry the plant is (older / worse managed -> more energy per tonne), and
    - whether it adopts renewable electricity (modern, well-managed plants adopt more).
  So renewable adopters look greener even before they adopt: the textbook confounding that fools naive comparisons.
  The treatment (renewable adoption) changes ONLY scope-2 accounting: it multiplies electricity emissions by (1 - share).
  Hence the true effect on any month is exactly  -(share_t - base_share) x electricity_kwh x grid_factor,
  and it is heterogeneous: bigger for electricity-heavy plants and dirtier grids.

Measured on 12 independent populations of 200 plants: the true effect on adopters averages -10%; adopters are
already ~4% greener in their first year (before adopting anything); a naive adopter-vs-non-adopter comparison
therefore reports about -15%, overstating the truth by 1.2x to 2.1x.

Everything is synthetic. Plants are named 'Sim Plant NNN'; the Sim_* tables hold the truth and are empty in real use.
"""
import argparse
import calendar
import math
import os
import sys
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from app.services import ops  # noqa: E402
from app.services.establishments import create_establishment  # noqa: E402
from app.twin import specs as S  # noqa: E402
from app.twin.accounting import Activity, Drivers, emissions, expected_activity  # noqa: E402

MIN_MONTHS = 30                    # >= 12 months before and after any adoption
MIN_MONTHS_DEGRADED = 36           # >= 24 clean months to learn from, then room for the drift to show
DEGRADATION_RANGE = (0.12, 0.30)   # final excess consumption of a degrading plant
SEASON = {"steel": (0.04, 3), "cement": (0.15, 2), "paper": (0.06, 10),      # (amplitude, peak month)
          "chemical": (0.06, 11), "textile": (0.12, 10), "automobile": (0.10, 3)}
FUEL_MIX = {"steel": {"coal": 0.65, "natural_gas": 0.30, "diesel": 0.05},
            "cement": {"coal": 0.80, "natural_gas": 0.10, "biomass": 0.10},
            "paper": {"biomass": 0.40, "natural_gas": 0.40, "coal": 0.20},
            "chemical": {"natural_gas": 0.85, "coal": 0.10, "diesel": 0.05},
            "textile": {"natural_gas": 0.55, "biomass": 0.30, "diesel": 0.15},
            "automobile": {"natural_gas": 0.80, "diesel": 0.20}}
CITIES = ["Udupi", "Mangaluru", "Pune", "Nagpur", "Coimbatore", "Surat", "Kolkata", "Vizag", "Jamshedpur", "Rajkot"]
TREATMENT_INTERCEPT = -0.55         # tuned so roughly 40% of plants adopt
SIM_SECTOR_LIST = list(S.SIM_SECTORS)


def last_full_months(n, today=None):
    d = today or datetime.now(timezone.utc).date()
    t = d.year * 12 + d.month - 2                       # the last full month
    return [f"{(t - n + 1 + i) // 12:04d}-{(t - n + 1 + i) % 12 + 1:02d}" for i in range(n)]


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def _draw_plants(rng, n, periods):
    mid = periods[len(periods) // 2]
    plants = []
    for i in range(n):
        sector = SIM_SECTOR_LIST[int(rng.integers(len(SIM_SECTOR_LIST)))]
        spec = S.SECTORS[sector]
        lo, hi = spec.capacity_t_range
        capacity = round(float(math.exp(rng.uniform(math.log(lo), math.log(hi)))), 1)
        commissioned = int(rng.integers(1990, 2022))
        modernity = float(np.clip(1 - ops.age_at(commissioned, mid) / 40.0, 0, 1))
        fuels, probs = zip(*FUEL_MIX[sector].items())
        plants.append(dict(
            idx=i, sector=sector, label=spec.label, capacity=capacity, commissioned=commissioned, modernity=modernity,
            automation=round(float(np.clip(0.15 + 0.6 * modernity + rng.normal(0, 0.12), 0, 1)), 3),
            mgmt=round(float(rng.beta(2.5, 2.5)), 3), fuel=str(rng.choice(fuels, p=probs)),
            grid=round(float(rng.uniform(0.70, 0.95)), 3), base_u=float(rng.uniform(0.55, 0.92)),
            latent=float(rng.normal()), base_renewable=round(float(rng.uniform(0, 0.12)), 4),
            t_mean=float(rng.uniform(22, 30)), t_amp=float(rng.uniform(4, 9)), growth=float(rng.normal(0.01, 0.012)),
            maint_month=int(rng.integers(2, 12)), city=CITIES[int(rng.integers(len(CITIES)))]))
    return plants


def _assign_treatment(rng, plants, periods, hidden):
    log_cap = np.log([p["capacity"] for p in plants])
    size_z = (log_cap - log_cap.mean()) / (log_cap.std() or 1.0)
    for p, z in zip(plants, size_z):
        logit = (TREATMENT_INTERCEPT + 1.1 * (2 * p["modernity"] - 1) + 0.9 * (2 * p["mgmt"] - 1)
                 + 0.5 * z + 0.4 * (p["base_u"] - 0.75) / 0.1 + 1.2 * hidden * p["latent"])
        p["propensity"] = _sigmoid(logit)
        p["treated"] = int(rng.uniform() < p["propensity"])
        if p["treated"]:
            p["t0"] = int(rng.integers(12, len(periods) - 12))        # >= 12 months before and after
            p["delta"] = round(float(rng.uniform(0.25, 0.6)), 4)
        else:
            p["t0"], p["delta"] = None, 0.0


def _assign_degradation(rng, plants, periods, n, magnitude_range=DEGRADATION_RANGE):
    """Pick `n` plants whose consumption drifts up from some month onward. Consumes randomness ONLY when n > 0, so the
    default (n = 0) reproduces earlier populations exactly."""
    for p in plants:
        p["deg"] = None
    if n <= 0:
        return
    if n > len(plants):
        raise ValueError("degraded cannot exceed the number of plants")
    for i in rng.choice(len(plants), size=n, replace=False):
        plants[int(i)]["deg"] = (int(rng.integers(24, len(periods) - 8)), round(float(rng.uniform(*magnitude_range)), 4))


def _simulate_plant(rng, p, periods, market, hidden, pretrend):
    """-> list of (stored_row, factual_breakdown, counterfactual_breakdown), one per month."""
    amp, peak = SEASON[p["sector"]]
    shock = 0.0
    rows = []
    for t, period in enumerate(periods):
        year, month = int(period[:4]), int(period[5:7])
        days = calendar.monthrange(year, month)[1]
        temp = p["t_mean"] + p["t_amp"] * math.cos(2 * math.pi * (month - 5.5) / 12) + rng.normal(0, 0.8)
        shock = 0.5 * shock + rng.normal(0, 0.04)

        u_plan = p["base_u"] * (1 + amp * math.cos(2 * math.pi * (month - peak) / 12)) * (1 + p["growth"] * t / 12)
        maintenance = month == p["maint_month"]
        u_actual = float(np.clip(u_plan * math.exp(market[t] + shock), 0.15, 1.05))
        planned = float(np.clip(u_plan, 0.2, 1.0))
        hours = days * 24 * float(np.clip(0.6 + 0.4 * min(u_actual, 1.0), 0.4, 0.98))
        if maintenance:
            u_actual, planned, hours = u_actual * 0.55, planned * 0.55, hours * 0.55
        production = u_actual * p["capacity"]

        extra = math.exp(-0.10 * hidden * p["latent"])                        # an unobserved operator-skill effect
        if p["treated"]:
            extra *= math.exp(-0.04 * pretrend * t / 12)                     # treated plants were already improving

        plant = ops.plant_for(p["profile"], p["label"], period)
        act = expected_activity(Drivers(round(production, 3), round(min(hours, S.HOURS_MAX), 2), round(temp, 2), extra), plant)
        drift = 1.0
        if p["deg"] and t >= p["deg"][0]:                                    # unexplained excess, ramping in over 3 months
            drift = 1 + p["deg"][1] * min(1.0, (t - p["deg"][0] + 1) / 3.0)
        share = p["base_renewable"]
        if p["treated"] and t >= p["t0"]:
            share = p["base_renewable"] + p["delta"] * min(1.0, (t - p["t0"] + 1) / 3.0)

        stored = dict(
            period=period, production_t=round(production, 3), operating_hours=round(min(hours, S.HOURS_MAX), 2),
            electricity_kwh=round(act.electricity_kwh * drift * math.exp(rng.normal(0, 0.025)), 2), renewable_share=round(min(share, 1.0), 4),
            fuel_gj=round(act.fuel_gj * drift * math.exp(rng.normal(0, 0.03)), 3),
            raw_material_t=round(act.raw_material_t * math.exp(rng.normal(0, 0.02)), 3),
            waste_t=round(act.waste_t * math.exp(rng.normal(0, 0.08)), 4), avg_temp_c=round(temp, 2),
            planned_production_t=round(planned * p["capacity"], 3), maintenance_flag=int(maintenance))

        # ground truth is computed from the STORED (rounded) values, exactly as periods_with_emissions will recompute it
        base_act = Activity(stored["production_t"], stored["electricity_kwh"], stored["renewable_share"], stored["fuel_gj"],
                            stored["raw_material_t"], stored["waste_t"])
        factual = emissions(base_act, plant)
        counter = emissions(Activity(base_act.production_t, base_act.electricity_kwh, p["base_renewable"], base_act.fuel_gj,
                                     base_act.raw_material_t, base_act.waste_t), plant)
        rows.append((stored, factual, counter))
    return rows


def populate(conn, rng, plants=120, months=48, hidden_confounding=0.0, pretrend_violation=0.0, today=None, degraded=0, degradation_range=DEGRADATION_RANGE):
    """Create `plants` synthetic establishments with `months` of operations and the ground truth. Caller commits."""
    if months < MIN_MONTHS:
        raise ValueError(f"months must be at least {MIN_MONTHS}")
    if degraded and months < MIN_MONTHS_DEGRADED:
        raise ValueError(f"months must be at least {MIN_MONTHS_DEGRADED} when degraded plants are requested")
    periods = last_full_months(months, today)
    pop = _draw_plants(rng, plants, periods)
    _assign_treatment(rng, pop, periods, hidden_confounding)
    _assign_degradation(rng, pop, periods, degraded, degradation_range)

    # shared market-demand factor per sector (an AR(1) process): plants in a sector move together
    market = {}
    for sector in SIM_SECTOR_LIST:
        m, series = 0.0, []
        for _ in periods:
            m = 0.7 * m + rng.normal(0, 0.03)
            series.append(m)
        market[sector] = series

    for p in pop:
        p["profile"] = dict(capacity_t=p["capacity"], commissioned_year=p["commissioned"], automation_level=p["automation"],
                            mgmt_score=p["mgmt"], fuel_type=p["fuel"], grid_factor=p["grid"], process_kg_per_t=None)

    for p in pop:
        rows = _simulate_plant(rng, p, periods, market[p["sector"]], hidden_confounding, pretrend_violation)
        baseline = round(sum(c.regulated for _, _, c in rows[:12]), 1)         # first-year regulated emissions, no treatment
        est = create_establishment(conn, f"Sim Plant {p['idx'] + 1:03d} ({p['label']})", p["label"], p["city"],
                                   baseline, int(periods[0][:4]) - 1)
        p["est_id"] = est
        ops.save_profile(conn, est, p["profile"])
        conn.executemany(
            """INSERT INTO Ops_Period (est_id, period, production_t, operating_hours, electricity_kwh, renewable_share, fuel_gj,
                                       raw_material_t, waste_t, avg_temp_c, planned_production_t, maintenance_flag)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            [(est, s["period"], s["production_t"], s["operating_hours"], s["electricity_kwh"], s["renewable_share"], s["fuel_gj"],
              s["raw_material_t"], s["waste_t"], s["avg_temp_c"], s["planned_production_t"], s["maintenance_flag"])
             for s, _, _ in rows])
        conn.executemany(
            """INSERT INTO Sim_Truth (est_id, period, factual_kg, counterfactual_kg, true_effect_kg,
                                      electricity_kg, fuel_kg, process_kg, material_kg, waste_kg) VALUES (?,?,?,?,?,?,?,?,?,?)""",
            [(est, s["period"], f.total, c.total, f.total - c.total, f.electricity_kg, f.fuel_kg, f.process_kg, f.material_kg, f.waste_kg)
             for s, f, c in rows])
        conn.execute("INSERT INTO Sim_Plant_Truth (est_id, treated, adoption_period, renewable_delta, propensity, latent_skill, base_renewable) "
                     "VALUES (?,?,?,?,?,?,?)",
                     (est, p["treated"], periods[p["t0"]] if p["treated"] else None, p["delta"], p["propensity"], p["latent"], p["base_renewable"]))
        if p["deg"]:
            conn.execute("INSERT INTO Sim_Degradation (est_id, start_period, magnitude) VALUES (?,?,?)", (est, periods[p["deg"][0]], p["deg"][1]))
        if p["treated"]:
            conn.execute("INSERT INTO Ops_Event (est_id, period, event_type, magnitude, note) VALUES (?,?,?,?,?)",
                         (est, periods[p["t0"]], "renewable_ppa", p["delta"], "simulated adoption"))

    return {"plants": len(pop), "months": months, "degraded": degraded, "periods": (periods[0], periods[-1]), "treated": sum(p["treated"] for p in pop),
            "est_ids": [p["est_id"] for p in pop]}


def build(out, plants=120, months=48, seed=1, hidden_confounding=0.0, pretrend_violation=0.0, force=False, admin_password=None, degraded=0, degradation_range=DEGRADATION_RANGE, demo=False):
    import seed as seed_module
    from app.db import connect
    seed_module.build(out, demo=demo, force=force, admin_password=admin_password)
    conn = connect(out)
    try:
        summary = populate(conn, np.random.default_rng(seed), plants, months, hidden_confounding, pretrend_violation, degraded=degraded, degradation_range=degradation_range)
        from app.services import emission_calc
        emission_calc.mark_provenance(conn, summary["est_ids"], "simulated")
        emission_calc.sync(conn)                       # lineage records for every simulated month
        conn.commit()
    finally:
        conn.close()
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "cc_lab.db"))
    ap.add_argument("--plants", type=int, default=120)
    ap.add_argument("--months", type=int, default=48)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--hidden-confounding", type=float, default=0.0)
    ap.add_argument("--pretrend-violation", type=float, default=0.0)
    ap.add_argument("--degraded", type=int, default=0, help="N plants whose energy use drifts 12-30%% above what their operating conditions explain")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    s = build(a.out, a.plants, a.months, a.seed, a.hidden_confounding, a.pretrend_violation, a.force, degraded=a.degraded)
    print(f"Created {a.out} (SYNTHETIC factory population with ground truth)")
    print(f"  {s['plants']} plants x {s['months']} months  ({s['periods'][0]} -> {s['periods'][1]})")
    if s["degraded"]:
        print(f"  {s['degraded']} plants develop an unexplained consumption excess (truth in Sim_Degradation)")
    print(f"  {s['treated']} plants adopt renewable electricity ({s['treated'] / s['plants']:.0%}); the truth is in the Sim_* tables")


if __name__ == "__main__":
    main()
