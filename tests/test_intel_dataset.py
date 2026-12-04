import math
from app import dialect
import os
import re
import sqlite3
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
import simulate_ops as SO  # noqa: E402

from app.db import connect  # noqa: E402
from app.intelligence import dataset as D  # noqa: E402
from app.services import ops  # noqa: E402
from app.twin.accounting import Activity, emissions  # noqa: E402

PW = "a-long-admin-pass"


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("ds") / "lab.db")
    SO.build(path, plants=30, months=36, seed=4, admin_password=PW)
    return path


@pytest.fixture(scope="module")
def panel(lab):
    return D.build_panel(connect(lab))


# ------------------------------------------------------------------ leakage guard
def test_driver_features_exclude_every_consumption_and_emission_variable():
    for f in D.FEATURE_SETS["drivers"]:
        assert not any(bad in f for bad in D.FORBIDDEN_IN_DRIVERS), f
    assert set(D.CONSUMPTION) <= set(D.FEATURE_SETS["consumption"]) and not set(D.CONSUMPTION) & set(D.FEATURE_SETS["drivers"])


def test_the_dataset_module_never_reads_the_simulator_truth():
    src = open(D.__file__).read().replace('Sim_* ground truth', '')
    assert "Sim_" not in src and "counterfactual" not in src


def test_the_target_is_not_among_the_features(panel):
    for fs in D.FEATURE_SETS.values():
        assert not {"y", "regulated_kg", "total_kg"} & set(fs)


# ------------------------------------------------------------------ correctness
def test_one_row_per_plant_month_with_no_missing_features(panel):
    assert len(panel) == 30 * 36 and not panel.duplicated(["est_id", "period"]).any()
    assert not panel[D.FEATURE_SETS["consumption"]].isna().any().any() and np.isfinite(panel.y).all()
    assert panel.t.min() == 0 and panel.t.max() == 35 and panel.groupby("est_id").t.nunique().eq(36).all()


def test_target_is_the_engines_regulated_emissions(lab, panel):
    c = connect(lab)
    est = int(panel.est_id.iloc[0])
    engine = {r["period"]: r["emissions"]["regulated"] for r in ops.periods_with_emissions(c, est)}
    sub = panel[panel.est_id == est]
    assert np.allclose(np.exp(sub.y.values), [engine[p] for p in sub.period], rtol=1e-12)
    assert np.allclose(sub.regulated_kg + sub.material_kg + sub.waste_kg, sub.total_kg, rtol=1e-12)


def test_features_are_computed_exactly_as_documented(lab, panel):
    c = connect(lab)
    r = c.execute("SELECT o.*, p.capacity_t, p.mgmt_score, p.grid_factor FROM Ops_Period o JOIN Plant_Profile p USING (est_id) ORDER BY o.est_id, o.period LIMIT 1").fetchone()
    row = panel[(panel.est_id == r["est_id"]) & (panel.period == r["period"])].iloc[0]
    month = int(r["period"][5:7])
    assert row.log_production == pytest.approx(math.log1p(r["production_t"]))
    assert row.utilization == pytest.approx(r["production_t"] / r["capacity_t"])
    assert row.month_sin == pytest.approx(math.sin(2 * math.pi * month / 12)) and row.month_cos == pytest.approx(math.cos(2 * math.pi * month / 12))
    assert row.log_capacity == pytest.approx(math.log(r["capacity_t"])) and row.mgmt_score == r["mgmt_score"]
    assert row.age_years == pytest.approx(ops.age_at(int(c.execute("SELECT commissioned_year FROM Plant_Profile WHERE est_id=?", (r["est_id"],)).fetchone()[0]), r["period"]))


def test_one_hot_columns_are_exclusive_and_complete(panel):
    assert (panel[[f"sector_{k}" for k in D.SECTOR_KEYS]].sum(axis=1) == 1).all()
    assert (panel[[f"fuel_{k}" for k in D.FUEL_KEYS]].sum(axis=1) == 1).all()
    assert set(panel.sector.unique()) <= set(D.SECTOR_KEYS)


def test_age_grows_with_time_for_the_same_plant(panel):
    one = panel[panel.est_id == panel.est_id.iloc[0]].sort_values("t")
    assert (np.diff(one.age_years) > 0).all() and one.age_years.iloc[-1] - one.age_years.iloc[0] == pytest.approx(35 / 12, abs=1e-6)


def test_missing_temperature_and_schedule_stay_missing_not_invented(tmp_path):
    path = str(tmp_path / "m.db")
    SO.build(path, plants=3, months=30, seed=1, admin_password=PW)
    c = dialect.connect(path)
    c.execute("UPDATE Ops_Period SET avg_temp_c = NULL, planned_production_t = NULL WHERE period = (SELECT MIN(period) FROM Ops_Period)")
    c.commit()
    df = D.build_panel(connect(path))
    first = df[df.t == 0]
    assert first.avg_temp_c.isna().all() and first.planned_utilization.isna().all() and df[df.t > 0].avg_temp_c.notna().all()


def test_subsetting_plants_and_empty_databases(lab, db_path):
    c = connect(lab)
    ids = [r[0] for r in c.execute("SELECT est_id FROM Plant_Profile LIMIT 3")]
    assert set(D.build_panel(c, ids).est_id) == set(ids)
    assert D.build_panel(connect(db_path)).empty


def test_months_with_no_emissions_are_dropped_not_logged(tmp_path):
    path = str(tmp_path / "z.db")
    SO.build(path, plants=2, months=30, seed=2, admin_password=PW)
    c = dialect.connect(path)
    c.execute("UPDATE Ops_Period SET production_t=0, electricity_kwh=0, fuel_gj=0, raw_material_t=0, waste_t=0 WHERE period=(SELECT MIN(period) FROM Ops_Period)")
    c.commit()
    df = D.build_panel(connect(path))
    assert len(df) == 2 * 29 and np.isfinite(df.y).all()
