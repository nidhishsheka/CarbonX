import hashlib
from app import dialect
import os
import sqlite3
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
import simulate_ops as SO  # noqa: E402

from app.db import connect  # noqa: E402
from app.services import ops  # noqa: E402
from app.twin.accounting import Drivers, expected_activity  # noqa: E402

PW = "a-long-admin-pass"


def digest(path):
    c = dialect.connect(path)
    rows = [tuple(r) for r in c.execute("SELECT * FROM Ops_Period ORDER BY ops_id").fetchall()
            + c.execute("SELECT * FROM Sim_Truth ORDER BY est_id, period").fetchall()]
    return hashlib.sha256(repr(rows).encode()).hexdigest()


def excess_ratio(path):
    """stored electricity / the noise-free physics for the stored drivers: ~1 unless something unexplained is going on."""
    conn = connect(path)
    rows = []
    for est in [r[0] for r in conn.execute("SELECT est_id FROM Plant_Profile")]:
        prof = ops.get_profile(conn, est)
        for r in conn.execute("SELECT * FROM Ops_Period WHERE est_id=? ORDER BY period", (est,)):
            plant = ops.plant_for(prof, prof["est_type"], r["period"])
            act = expected_activity(Drivers(r["production_t"], r["operating_hours"], r["avg_temp_c"]), plant)
            rows.append((est, r["period"], r["electricity_kwh"] / act.electricity_kwh, r["fuel_gj"] / act.fuel_gj))
    return pd.DataFrame(rows, columns=["est_id", "period", "elec", "fuel"])


@pytest.fixture(scope="module")
def degraded_lab(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("deg") / "d.db")
    summary = SO.build(path, plants=60, months=48, seed=5, degraded=8, admin_password=PW)
    return path, summary


def test_off_by_default_and_the_default_population_is_unchanged(tmp_path):
    a, b = str(tmp_path / "a.db"), str(tmp_path / "b.db")
    SO.build(a, plants=20, months=36, seed=3, admin_password=PW)
    SO.build(b, plants=20, months=36, seed=3, degraded=0, admin_password=PW)
    assert digest(a) == digest(b)
    assert dialect.connect(a).execute("SELECT COUNT(*) FROM Sim_Degradation").fetchone()[0] == 0


def test_requested_plants_are_recorded_with_sensible_timing_and_size(degraded_lab):
    path, summary = degraded_lab
    c = dialect.connect(path)
    rows = c.execute("SELECT d.est_id, d.start_period, d.magnitude FROM Sim_Degradation d").fetchall()
    assert len(rows) == 8 == summary["degraded"]
    periods = sorted(r[0] for r in c.execute("SELECT DISTINCT period FROM Ops_Period"))
    for est, start, mag in rows:
        assert periods.index(start) >= 24 and periods.index(start) <= 48 - 9          # 24 clean months, then room to show
        assert SO.DEGRADATION_RANGE[0] <= mag <= SO.DEGRADATION_RANGE[1]


def test_degraded_plants_really_consume_more_than_their_conditions_explain(degraded_lab):
    path, _ = degraded_lab
    ratio = excess_ratio(path)
    c = dialect.connect(path)
    deg = {e: (s, m) for e, s, m in c.execute("SELECT est_id, start_period, magnitude FROM Sim_Degradation")}
    healthy = ratio[~ratio.est_id.isin(deg)]
    assert abs(healthy.elec.mean() - 1) < 0.01 and abs(healthy.fuel.mean() - 1) < 0.01          # only measurement noise
    for est, (start, mag) in deg.items():
        r = ratio[ratio.est_id == est].sort_values("period")
        assert abs(r[r.period < start].fuel.mean() - 1) < 0.03                                    # clean before the drift
        assert r[r.period >= start].fuel.iloc[3:].mean() == pytest.approx(1 + mag, abs=0.04)      # fully ramped in afterwards
        assert r[r.period >= start].elec.iloc[3:].mean() == pytest.approx(1 + mag, abs=0.06)


def test_degradation_does_not_disturb_the_treatment_truth(degraded_lab):
    path, _ = degraded_lab
    df = dialect.read_sql_query("""SELECT o.electricity_kwh, o.renewable_share, f.grid_factor, p.base_renewable, t.true_effect_kg, p.adoption_period, o.period, p.treated
                              FROM Ops_Period o JOIN Sim_Truth t USING (est_id, period) JOIN Sim_Plant_Truth p USING (est_id) JOIN Plant_Profile f USING (est_id)""", dialect.connect(path))
    post = df[df.treated.eq(1) & (df.period >= df.adoption_period)]
    assert np.allclose(post.true_effect_kg, -(post.renewable_share - post.base_renewable) * post.electricity_kwh * post.grid_factor, rtol=1e-9, atol=1e-6)


def test_validation(tmp_path):
    with pytest.raises(ValueError, match="cannot exceed"):
        SO.build(str(tmp_path / "x.db"), plants=5, months=48, degraded=6, admin_password=PW)
    with pytest.raises(ValueError, match="at least 36"):
        SO.build(str(tmp_path / "y.db"), plants=5, months=32, degraded=1, admin_password=PW)
