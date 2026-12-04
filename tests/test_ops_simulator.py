import hashlib
from app import dialect
import os
import sqlite3
import sys
import time

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
import simulate_ops as SO  # noqa: E402

from app.db import connect  # noqa: E402
from app.services import ops  # noqa: E402
from app.services.integrity import check_invariants  # noqa: E402
from app.twin.accounting import Plant, intensity_multiplier  # noqa: E402

PW = "a-long-admin-pass"


def build(tmp_path, name, **kw):
    path = str(tmp_path / f"{name}.db")
    kw.setdefault("plants", 120)
    summary = SO.build(path, admin_password=PW, **kw)
    return path, summary


def frame(path):
    c = dialect.connect(path)
    try:
        df = dialect.read_sql_query(
            """SELECT o.*, e.est_type AS sector, t.factual_kg, t.counterfactual_kg, t.true_effect_kg, t.electricity_kg, t.fuel_kg,
                      p.treated, p.adoption_period, p.renewable_delta AS delta, p.base_renewable, p.propensity, p.latent_skill,
                      f.capacity_t, f.commissioned_year, f.mgmt_score, f.grid_factor
               FROM Ops_Period o JOIN Sim_Truth t USING (est_id, period) JOIN Sim_Plant_Truth p USING (est_id)
               JOIN Plant_Profile f USING (est_id) JOIN Establishment e USING (est_id)""", c)
    finally:
        c.close()
    idx = {p: i for i, p in enumerate(sorted(df.period.unique()))}
    df["t"] = df.period.map(idx)
    df["post"] = df.treated.eq(1) & (df.period >= df.adoption_period)
    df["li"] = np.log(df.factual_kg / df.production_t.clip(lower=1e-9))
    df["li_cf"] = np.log(df.counterfactual_kg / df.production_t.clip(lower=1e-9))
    return df


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    path, summary = build(tmp_path_factory.mktemp("lab"), "lab", months=48, seed=1)
    return path, summary, frame(path)


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    path, summary = build(tmp_path_factory.mktemp("big"), "big", plants=300, months=48, seed=3)
    return path, summary, frame(path)


def within_plant_trend(df, col="li_cf"):
    """Per-group trend (per year) of col, calendar-aligned and net of plant means, so levels and seasonality cancel."""
    d = df.assign(y=df[col] - df.groupby("est_id")[col].transform("mean"), tt=df.t / 12 - df.groupby("est_id").t.transform("mean") / 12)
    return {g: (x.y * x.tt).sum() / (x.tt ** 2).sum() for g, x in d.groupby("treated")}


# ------------------------------------------------------------------ structure
def test_population_shape_and_integrity(lab):
    path, summary, df = lab
    assert summary["plants"] == 120 and len(df) == 120 * 48
    assert df.groupby("est_id").period.nunique().eq(48).all() and not df.duplicated(["est_id", "period"]).any()
    c = connect(path)
    assert check_invariants(c) == []
    assert c.execute("SELECT COUNT(*) FROM Establishment WHERE est_name LIKE 'Sim Plant %'").fetchone()[0] == 120
    for table in ("Plant_Profile", "Sim_Plant_Truth", "Baseline_Emission", "Carbon_Credit", "Credit_Wallet"):
        assert c.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 120
    periods = sorted(df.period.unique())
    assert len(periods) == 48 and all(b > a for a, b in zip(periods, periods[1:]))


def test_values_are_physically_plausible(lab):
    _, _, df = lab
    assert df[["production_t", "electricity_kwh", "fuel_gj", "raw_material_t", "waste_t"]].ge(0).all().all()
    assert df.operating_hours.le(744).all() and df.renewable_share.between(0, 1).all()
    util = df.production_t / df.capacity_t
    assert util.between(0.05, 1.06).all() and 0.55 < util.mean() < 0.85
    assert not df.select_dtypes("number").isna().any().any()
    assert df.avg_temp_c.between(5, 45).all()


def test_runs_fast_enough_to_be_a_dev_tool(tmp_path):
    t = time.time()
    build(tmp_path, "speed", plants=120, months=48, seed=9)
    assert time.time() - t < 20


def test_determinism_and_seed_sensitivity(tmp_path):
    def digest(p):
        c = dialect.connect(p)
        return hashlib.sha256(repr([tuple(r) for r in c.execute("SELECT * FROM Ops_Period ORDER BY ops_id").fetchall()] + [tuple(r) for r in c.execute("SELECT * FROM Sim_Truth ORDER BY est_id, period").fetchall()]).encode()).hexdigest()
    a, _ = build(tmp_path, "a", plants=30, months=36, seed=5)
    b, _ = build(tmp_path, "b", plants=30, months=36, seed=5)
    c, _ = build(tmp_path, "c", plants=30, months=36, seed=6)
    assert digest(a) == digest(b) != digest(c)


def test_needs_enough_history_for_before_and_after(tmp_path):
    with pytest.raises(ValueError, match="at least 30"):
        build(tmp_path, "short", plants=5, months=20)


def test_truth_tables_are_empty_in_a_normal_database(db_path):
    c = dialect.connect(db_path)
    for t in ("Sim_Truth", "Sim_Plant_Truth", "Ops_Period", "Plant_Profile"):
        assert c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] == 0


# ------------------------------------------------------------------ ground truth is consistent with the production code path
def test_truth_matches_the_accounting_engine_on_the_stored_data(lab):
    """Recompute every plant-month through ops.periods_with_emissions (what the app uses) and compare to the recorded truth."""
    path, _, df = lab
    c = connect(path)
    truth = df.set_index(["est_id", "period"])
    for est in df.est_id.unique()[:40]:
        for row in ops.periods_with_emissions(c, int(est)):
            tr = truth.loc[(est, row["period"])]
            assert row["emissions"]["total"] == pytest.approx(tr.factual_kg, rel=1e-9)
            assert row["emissions"]["electricity_kg"] == pytest.approx(tr.electricity_kg, rel=1e-9)
            assert row["emissions"]["fuel_kg"] == pytest.approx(tr.fuel_kg, rel=1e-9)


def test_counterfactual_equals_factual_for_untreated_plants_and_before_adoption(lab):
    _, _, df = lab
    quiet = df[~df.post]
    assert (quiet.true_effect_kg == 0).all()
    assert np.allclose(quiet.factual_kg, quiet.counterfactual_kg, rtol=0, atol=1e-6)


def test_effect_is_negative_after_adoption_and_exactly_the_scope2_accounting_identity(lab):
    _, _, df = lab
    post = df[df.post]
    assert len(post) > 0 and (post.true_effect_kg < 0).all()
    identity = -(post.renewable_share - post.base_renewable) * post.electricity_kwh * post.grid_factor
    assert np.allclose(post.true_effect_kg, identity, rtol=1e-9, atol=1e-6)


def test_adoption_ramps_over_three_months_then_holds(lab):
    _, _, df = lab
    for est, g in list(df[df.treated == 1].groupby("est_id"))[:15]:
        g = g.sort_values("t")
        t0 = g[g.period == g.adoption_period.iloc[0]].t.iloc[0]
        step = (g.set_index("t").renewable_share - g.base_renewable.iloc[0]) / g.delta.iloc[0]
        assert np.allclose(step[:t0], 0, atol=1e-3)
        assert np.allclose([step[t0], step[t0 + 1], step[t0 + 2]], [1 / 3, 2 / 3, 1], atol=2e-3)
        assert np.allclose(step[t0 + 2:], 1, atol=2e-3)


def test_treatment_timing_and_parameters(big):
    path, summary, df = big
    pl = df.drop_duplicates("est_id")
    treated = pl[pl.treated == 1]
    assert 0.25 < pl.treated.mean() < 0.55
    t0 = df[df.period == df.adoption_period].set_index("est_id").t
    assert (t0.reindex(treated.est_id) >= 12).all() and (47 - t0.reindex(treated.est_id) >= 11).all()
    assert treated.delta.between(0.25, 0.6).all() and pl.base_renewable.between(0, 0.12).all()
    c = dialect.connect(path)
    assert c.execute("SELECT COUNT(*) FROM Ops_Event WHERE event_type='renewable_ppa'").fetchone()[0] == int(pl.treated.sum())


# ------------------------------------------------------------------ the planted confounding is real
def test_adopters_are_younger_and_better_managed(big):
    _, _, df = big
    pl = df.drop_duplicates("est_id").assign(age=2026 - df.drop_duplicates("est_id").commissioned_year)
    g = pl.groupby("treated")[["age", "mgmt_score"]].mean()
    assert g.loc[1, "age"] < g.loc[0, "age"] - 2 and g.loc[1, "mgmt_score"] > g.loc[0, "mgmt_score"] + 0.03


def selection_stats(df):
    """(true effect on treated, selection gap before adoption, naive post-period estimate), all as fractions."""
    true_att = (df[df.post].true_effect_kg / df[df.post].counterfactual_kg).mean()
    first_year = df[df.t < 12].groupby(["sector", "treated"]).li.mean().unstack()
    last_year = df[df.t >= 36].groupby(["sector", "treated"]).li.mean().unstack()
    return (true_att, np.expm1((first_year[1] - first_year[0]).mean()), np.expm1((last_year[1] - last_year[0]).mean()))


def test_naive_comparison_is_biased_and_overstates_the_effect_in_every_population(tmp_path):
    """The whole point of the planted confounding. One population is noisy (the selection gap ranged from -0.1% to -7.6% across
    12 seeds), so assert the PROPERTY over several independent populations, with thresholds from that measured spread."""
    gaps, ratios, mult_gaps = [], [], []
    for seed in range(1, 7):
        path, _ = build(tmp_path, f"conf{seed}", plants=150, months=48, seed=seed)
        df = frame(path)
        true_att, selection_gap, naive = selection_stats(df)
        assert true_att < -0.05                                                       # adoption genuinely lowers emissions
        assert selection_gap < 0                                                      # adopters were already greener, before adopting
        assert naive < true_att                                                       # so the naive estimate overshoots the truth
        gaps.append(selection_gap)
        ratios.append(naive / true_att)
        pl = df.drop_duplicates("est_id")
        mult = pl.apply(lambda r: intensity_multiplier(Plant(age_years=2026 - r.commissioned_year, mgmt_score=r.mgmt_score)), axis=1)
        mult_gaps.append(mult[pl.treated == 1].mean() / mult[pl.treated == 0].mean() - 1)
    assert np.mean(gaps) < -0.02 and np.mean(ratios) > 1.3
    assert max(mult_gaps) < 0                                                         # the structural cause, deterministic per plant


def test_hidden_confounder_knob_controls_both_links(tmp_path):
    def corrs(h):
        path, _ = build(tmp_path, f"h{h}", plants=400, months=36, seed=11, hidden_confounding=h)
        df = frame(path)
        pl = df.drop_duplicates("est_id")
        inten = df.groupby("est_id").li.mean().rename("li").reset_index().merge(pl[["est_id", "sector", "latent_skill", "propensity"]])
        inten["li"] -= inten.groupby("sector").li.transform("mean")
        return np.corrcoef(pl.propensity, pl.latent_skill)[0, 1], np.corrcoef(inten.li, inten.latent_skill)[0, 1]
    off_prop, off_int = corrs(0.0)
    on_prop, on_int = corrs(1.0)
    assert abs(off_prop) < 0.12 and abs(off_int) < 0.12
    assert on_prop > 0.3 and on_int < -0.12


def test_parallel_trends_hold_by_default_and_break_on_request(tmp_path):
    p0, _ = build(tmp_path, "pt0", plants=150, months=48, seed=2)
    p1, _ = build(tmp_path, "pt1", plants=150, months=48, seed=2, pretrend_violation=2.0)
    s0, s1 = within_plant_trend(frame(p0)), within_plant_trend(frame(p1))
    assert abs(s0[1] - s0[0]) < 0.01
    assert s1[1] - s1[0] < -0.03


def test_effects_are_heterogeneous(big):
    _, _, df = big
    post = df[df.post]
    per_plant = post.groupby("est_id").true_effect_kg.mean().abs()
    assert per_plant.quantile(0.9) > 4 * per_plant.quantile(0.1)                    # absolute effect varies a lot
    rel = post.assign(rel=-post.true_effect_kg / post.counterfactual_kg).groupby("sector").rel.mean()
    assert rel["Paper"] > 2 * rel["Cement"]                                          # relative effect depends on electricity share


# ------------------------------------------------------------------ the generator really encodes the physics it claims to
def test_cement_has_a_monsoon_slump_and_every_plant_has_one_maintenance_month_a_year(big):
    _, _, df = big
    cement = df[df.sector == "Cement"].copy()
    cement["m"] = cement.period.str[5:7].astype(int)
    cement["util"] = cement.production_t / cement.capacity_t
    assert cement[cement.m.isin([2, 3])].util.mean() > cement[cement.m.isin([8, 9])].util.mean() * 1.1
    full_years = df[df.t < 36].groupby("est_id").maintenance_flag.sum()
    assert full_years.eq(3).all()                                                    # exactly one per year over 36 months
    m = df[df.maintenance_flag == 1]
    assert (m.production_t / m.planned_production_t).between(0.3, 2.0).all() and (m.production_t < m.capacity_t * 0.7).mean() > 0.9


def test_summers_are_hot_and_partial_load_costs_energy(big):
    _, _, df = big
    month = df.period.str[5:7].astype(int)
    assert df[month.isin([5, 6])].avg_temp_c.mean() > df[month.isin([12, 1])].avg_temp_c.mean() + 5
    d = df[(df.sector == "Steel") & (df.maintenance_flag == 0)].copy()
    d["util"] = d.production_t / d.capacity_t
    low, high = d[d.util < d.util.quantile(0.2)], d[d.util > d.util.quantile(0.8)]
    assert np.log(low.electricity_kwh / low.production_t).mean() > np.log(high.electricity_kwh / high.production_t).mean() + 0.02


def test_older_plants_use_more_energy_per_tonne(big):
    _, _, df = big
    d = df[df.maintenance_flag == 0].copy()
    d["spec"] = np.log(d.fuel_gj / d.production_t)
    d["spec"] -= d.groupby("sector").spec.transform("mean")
    plant = d.groupby("est_id").agg(spec=("spec", "mean"), year=("commissioned_year", "first"))
    assert np.corrcoef(plant.year, plant.spec)[0, 1] < -0.15


def test_fuel_mix_matches_the_sector_story(big):
    fuels = dialect.read_sql_query("SELECT f.fuel_type, e.est_type sector FROM Plant_Profile f JOIN Establishment e USING (est_id)", dialect.connect(big[0]))
    assert (fuels[fuels.sector == "Steel"].fuel_type == "coal").mean() > 0.45
    assert (fuels[fuels.sector == "Chemical"].fuel_type == "natural_gas").mean() > 0.65


# ------------------------------------------------------------------ one database for everything
def test_exchange_simulation_and_factory_population_coexist(tmp_path):
    import simulate
    res = simulate.run(str(tmp_path / "both.db"), days=20, seed_value=4, admin_password=PW, plants=30)
    assert res["invariant_problems"] == [] and res["ledger"]["ok"] and res["factory"]["plants"] == 30
    c = dialect.connect(res["db"])
    assert c.execute("SELECT COUNT(*) FROM Ops_Period").fetchone()[0] == 30 * 48
    assert c.execute("SELECT COUNT(*) FROM Market_History").fetchone()[0] >= 15
    assert c.execute("SELECT COUNT(*) FROM Establishment").fetchone()[0] == 28 + 30
