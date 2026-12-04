"""Causal estimators graded against the simulator's planted truth, including the two failure modes it can switch on,
plus the data layer's guarantees (no leakage of Sim_* truth, covariates predate treatment)."""
import os
from app import dialect
import re
import sqlite3

import numpy as np
import pytest

import simulate_ops as SO
from app.causal import data as CD
from app.causal import did as DD
from app.causal import estimators as E
from app.causal import evaluation as EV
from app.causal import hte as H
from app.db import connect

PW = "x" * 12
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make(tmp_path_factory, name, seed, plants=200, **kw):
    path = str(tmp_path_factory.mktemp(name) / "lab.db")
    SO.build(path, plants=plants, months=48, seed=seed, force=True, admin_password=PW, **kw)
    return path


class Lab:
    def __init__(self, path):
        self.path = path
        self._conn = connect(path)
        self.st = CD.Study(self._conn)
        self.df = self.st.cross_section()
        self.truth, self.per_plant = EV.true_att(self.conn, self.st, self.df)
        self.y, self.t = self.df.y.to_numpy(), self.df.t.to_numpy()
        self.Xs, _ = CD.design(self.df, CD.covariate_names(self.df, False))
        self.Xp, _ = CD.design(self.df, CD.covariate_names(self.df, True))
        self.Y, self.g, _, _ = self.st.panel()
        self.by, _ = DD.event_study(self.Y, self.g)

    @property
    def conn(self):
        """On PostgreSQL the test layer copies a database by cloning it, which needs every session on it closed (it ends them).
        The lab is read-only, so a session that was ended is simply replaced."""
        try:
            self._conn.execute("SELECT 1").fetchone()
        except Exception:                                                  # noqa: BLE001
            self._conn = connect(self.path)
        return self._conn

    def bias(self, v):
        return v - self.truth


@pytest.fixture(scope="module")
def clean_lab(tmp_path_factory):
    return Lab(make(tmp_path_factory, "clean", 11))


@pytest.fixture(scope="module")
def hidden_lab(tmp_path_factory):
    return Lab(make(tmp_path_factory, "hidden", 11, hidden_confounding=1.0))


@pytest.fixture(scope="module")
def trend_lab(tmp_path_factory):
    return Lab(make(tmp_path_factory, "trend", 11, pretrend_violation=1.0))


# ---------------------------------------------------------------------------------------------------------- the truth itself
def test_planted_truth_is_a_real_reduction_and_heterogeneous(clean_lab):
    vals = np.array(list(clean_lab.per_plant.values()))
    assert len(vals) == clean_lab.t.sum() and (vals < 0).all() and vals.std() > 0.05
    assert -0.45 < clean_lab.truth < -0.1


def test_true_effect_is_the_scope2_formula(clean_lab):
    """Independent re-derivation of one plant's effect from OBSERVED electricity and shares, not from Sim_Truth's stored difference."""
    c, st = clean_lab.conn, clean_lab.st
    est = int(clean_lab.df.index[clean_lab.df.t == 1][0])
    base = c.execute("SELECT base_renewable FROM Sim_Plant_Truth WHERE est_id=?", (est,)).fetchone()[0]
    grid = c.execute("SELECT grid_factor FROM Plant_Profile WHERE est_id=?", (est,)).fetchone()[0]
    first = st.periods[st.T - CD.POST_MONTHS]
    rows = c.execute("SELECT electricity_kwh, renewable_share FROM Ops_Period WHERE est_id=? AND period>=?", (est, first)).fetchall()
    delta_kg = sum(-(r["renewable_share"] - base) * r["electricity_kwh"] * grid for r in rows)
    reg_f = float(clean_lab.df.loc[est, "regulated_kg_last12"])
    assert clean_lab.per_plant[est] == pytest.approx(np.log(reg_f / (reg_f - delta_kg)), rel=1e-6)


# ---------------------------------------------------------------------------------------------------- clean world
def test_clean_world_adjusted_methods_and_did_recover_the_effect_and_naive_does_not(clean_lab):
    L = clean_lab
    assert abs(L.bias(E.naive(L.y, L.t))) > 0.08
    assert abs(L.bias(E.aipw(L.Xs, L.y, L.t))) < 0.03
    assert abs(L.bias(E.aipw(L.Xp, L.y, L.t))) < 0.03
    assert abs(L.bias(E.imputation(L.Xs, L.y, L.t))) < 0.03
    assert abs(L.bias(DD.headline(L.by))) < 0.01
    assert abs(L.bias(DD.pretrend_adjusted(L.by))) < 0.012
    assert abs(L.bias(DD.twfe(L.Y, L.g))) < 0.04
    assert abs(DD.pretrend(L.by)[0]) < 0.01 and abs(DD.pretrend(L.by)[1]) < 0.001


def test_clean_world_intervals_contain_the_truth(clean_lab):
    L = clean_lab
    ci = DD.bootstrap(L.Y, L.g, DD.headline_of, B=60, seed=0)
    assert ci["lo"] - 0.01 <= L.truth <= ci["hi"] + 0.01
    a = E.bootstrap(lambda idx: E.aipw(L.Xp[idx], L.y[idx], L.t[idx]), L.t, B=60, seed=0)
    assert a["lo"] - 0.01 <= L.truth <= a["hi"] + 0.01


def test_heterogeneity_learner_finds_the_electricity_share_mechanism(clean_lab):
    L = clean_lab
    mods = ["base_elec_share", "grid_factor", "mgmt_score", "age_years", "automation", "log_capacity", "base_util"]
    phi, *_ = H.pseudo_outcomes(L.Xp, L.y, L.t)
    M = L.df[mods].to_numpy(float)
    oof, full = H.fit_cate(M, phi)
    cal = H.calibration(phi, oof)
    adopters = np.where(L.t == 1)[0]
    q = H.rank_quality(oof[adopters], [L.per_plant[int(L.df.index[i])] for i in adopters])
    imp = H.importances(full, M, phi, mods)
    assert max(imp, key=imp.get) == "base_elec_share" and imp["base_elec_share"] > 0.5
    assert 0.6 < cal["slope"] < 1.5 and q["spearman"] > 0.6 and q["rmse"] < 0.8 * q["rmse_constant"]


# ------------------------------------------------------------------------------------------------ hidden confounding
def test_hidden_confounding_defeats_every_covariate_adjustment_method_but_not_did(hidden_lab):
    L = hidden_lab
    for name, v in [("regression", E.regression(L.Xs, L.y, L.t)), ("imputation", E.imputation(L.Xs, L.y, L.t)),
                    ("aipw", E.aipw(L.Xs, L.y, L.t)), ("ipw", E.ipw(L.Xs, L.y, L.t)[0])]:
        assert L.bias(v) < -0.06, name                         # all overstate the reduction: skilled operators adopt AND emit less
    assert abs(L.bias(DD.headline(L.by))) < 0.01               # a fixed trait is differenced away


def test_a_pre_period_proxy_recovers_most_of_the_hidden_confounding(hidden_lab):
    L = hidden_lab
    assert abs(L.bias(E.aipw(L.Xp, L.y, L.t))) < 0.04 < abs(L.bias(E.aipw(L.Xs, L.y, L.t)))


def test_the_graph_predicts_this_failure():
    from app.causal.dag import carbonx_dag
    assert carbonx_dag(hidden_confounder=True).adjustment_sets("T", "Y") == []


# --------------------------------------------------------------------------------------------- pre-trend violation
def test_pretrend_violation_breaks_plain_did_is_flagged_and_the_adjustment_repairs_it(trend_lab):
    L = trend_lab
    assert L.bias(DD.headline(L.by)) < -0.015
    placebo, slope = DD.pretrend(L.by)
    assert placebo > 0.008 and slope < -0.0015
    assert abs(L.bias(DD.pretrend_adjusted(L.by))) < 0.012
    ci = DD.bootstrap(L.Y, L.g, lambda Yb, gb: DD.pretrend(DD.event_study(Yb, gb)[0])[1], B=60, seed=0)
    assert ci["hi"] < 0                                        # the pre-adoption slope is statistically distinguishable from flat


def test_pretrend_violation_also_contaminates_cross_sectional_estimators(trend_lab):
    L = trend_lab
    assert L.bias(E.aipw(L.Xp, L.y, L.t)) < -0.05


# ------------------------------------------------------------------------------------------------------- data layer
def test_covariates_are_measured_before_treatment_and_ignore_later_data(clean_lab, tmp_path):
    """Scramble every month after the first 12: covariates must not move, only the outcome may."""
    import shutil
    path = str(tmp_path / "copy.db")
    shutil.copy(clean_lab.path, path)
    c = dialect.connect(path)
    cut = clean_lab.st.periods[CD.PRE_MONTHS]
    c.execute("UPDATE Ops_Period SET production_t = production_t * 1.7, electricity_kwh = electricity_kwh * 0.6, renewable_share = 0.9, "
              "avg_temp_c = avg_temp_c + 5 WHERE period >= ?", (cut,))
    c.commit()
    c.close()
    df2 = CD.Study(connect(path)).cross_section()
    cols = ["log_capacity", "age_years", "automation", "mgmt_score", "grid_factor", "base_util", "base_elec_share", "pre_outcome"]
    assert np.allclose(clean_lab.df[cols].to_numpy(), df2[cols].to_numpy())
    assert not np.allclose(clean_lab.df.y.to_numpy(), df2.y.to_numpy())


def test_analysis_never_needs_the_ground_truth_tables(clean_lab, tmp_path):
    """Delete every Sim_* row: the whole study must produce identical numbers (nothing leaks from the truth)."""
    import shutil
    path = str(tmp_path / "nosim.db")
    shutil.copy(clean_lab.path, path)
    c = dialect.connect(path)
    for t in ("Sim_Truth", "Sim_Plant_Truth", "Sim_Degradation"):
        c.execute(f"DELETE FROM {t}")
    c.commit()
    c.close()
    st = CD.Study(connect(path))
    df = st.cross_section()
    assert np.allclose(df.y.to_numpy(), clean_lab.df.y.to_numpy()) and (df.t.to_numpy() == clean_lab.t).all()
    Y, g, _, _ = st.panel()
    assert DD.headline(DD.event_study(Y, g)[0]) == pytest.approx(DD.headline(clean_lab.by))


def test_only_evaluation_module_may_mention_the_truth_tables():
    offenders = []
    for base in (os.path.join(ROOT, "app", "causal"), os.path.join(ROOT, "app", "services"), os.path.join(ROOT, "app", "web")):
        for name in os.listdir(base):
            if name.endswith(".py") and not (base.endswith("causal") and name == "evaluation.py"):
                src = open(os.path.join(base, name)).read()
                code = "\n".join(l for l in src.splitlines() if not l.strip().startswith("#"))
                if re.search(r"Sim_(Truth|Plant_Truth|Degradation)|latent_skill|true_effect", code):
                    offenders.append(name)
    assert offenders == [], offenders


def test_late_adopters_are_excluded_and_counted_not_silently_kept(clean_lab):
    ex = clean_lab.st.excluded
    assert set(ex) == {"adopted_before_a_clean_pre_period", "adopted_too_late_to_finish_ramp"}
    assert len(clean_lab.df) + sum(ex.values()) + clean_lab.st.dropped_incomplete == len(clean_lab.st.ids)
    assert (clean_lab.df.g[clean_lab.df.g >= 0] + CD.RAMP_MONTHS - 1 <= clean_lab.st.T - CD.POST_MONTHS).all()


def test_study_refuses_unusable_data(tmp_path):
    path = str(tmp_path / "empty.db")
    import seed
    seed.build(path, demo=False, admin_password=PW)
    with pytest.raises(CD.CausalDataError):
        CD.Study(connect(path))
    lab = make_pytest_tmp(tmp_path)
    c = connect(lab)
    c.execute("DELETE FROM Ops_Event")
    c.commit()
    with pytest.raises(CD.CausalDataError):
        CD.Study(c).cross_section()                             # no adopters recorded


def make_pytest_tmp(tmp_path):
    path = str(tmp_path / "noev.db")
    SO.build(path, plants=40, months=36, seed=2, force=True, admin_password=PW)
    return path


def test_pct_conversion():
    assert CD.pct(np.log(0.8)) == pytest.approx(-20.0) and CD.pct(0.0) == 0.0


def test_outcome_is_log_regulated_intensity_from_the_raw_tables(clean_lab):
    c = clean_lab.conn
    est = int(clean_lab.df.index[0])
    first = clean_lab.st.periods[clean_lab.st.T - CD.POST_MONTHS]
    prof = c.execute("SELECT * FROM Plant_Profile p JOIN Establishment e ON e.est_id=p.est_id WHERE p.est_id=?", (est,)).fetchone()
    from app.services import ops
    from app.twin.accounting import Activity, emissions
    reg = prod = 0.0
    for r in c.execute("SELECT * FROM Ops_Period WHERE est_id=? AND period>=?", (est, first)):
        b = emissions(Activity(r["production_t"], r["electricity_kwh"], r["renewable_share"], r["fuel_gj"], r["raw_material_t"], r["waste_t"]),
                      ops.plant_for(prof, prof["est_type"], r["period"]))
        reg += b.regulated
        prod += r["production_t"]
    assert clean_lab.df.loc[est, "y"] == pytest.approx(np.log(reg / prod))


def test_deseasonalised_panel_has_zero_sector_month_mean_for_never_adopters(clean_lab):
    Y, g, ids, sec = clean_lab.st.panel()
    months = np.array([int(p[5:7]) for p in clean_lab.st.periods])
    ctrl = g < 0
    for s in np.unique(sec):
        for m in range(1, 13):
            rows = ctrl & (sec == s)
            if rows.any():
                assert abs(Y[np.ix_(rows, months == m)].mean()) < 1e-9


def test_first_adoption_event_wins_and_too_early_adopters_are_excluded(clean_lab, tmp_path):
    import shutil
    path = str(tmp_path / "events.db")
    shutil.copy(clean_lab.path, path)
    c = dialect.connect(path)
    est = int(clean_lab.df.index[clean_lab.df.t == 1][0])
    early, late = clean_lab.st.periods[5], clean_lab.st.periods[30]
    first_real = c.execute("SELECT period FROM Ops_Event WHERE est_id=?", (est,)).fetchone()[0]
    c.execute("INSERT INTO Ops_Event (est_id, period, event_type, magnitude, note) VALUES (?,?,?,?,?)", (est, late, "renewable_ppa", 0.3, "dup"))
    c.commit()
    assert CD.adoption_events(c)[est] == min(first_real, late)
    c.execute("INSERT INTO Ops_Event (est_id, period, event_type, magnitude, note) VALUES (?,?,?,?,?)", (est, early, "renewable_ppa", 0.3, "early"))
    c.commit()
    assert CD.adoption_events(c)[est] == early
    st = CD.Study(c)
    assert st.excluded["adopted_before_a_clean_pre_period"] == clean_lab.st.excluded["adopted_before_a_clean_pre_period"] + 1
    assert est not in st.cross_section().index
