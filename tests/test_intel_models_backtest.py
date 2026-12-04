import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
import simulate_ops as SO  # noqa: E402

from app.db import connect  # noqa: E402
from app.intelligence import backtest as B  # noqa: E402
from app.intelligence import dataset as D  # noqa: E402
from app.intelligence import models as M  # noqa: E402

PW = "a-long-admin-pass"


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("im") / "lab.db")
    SO.build(path, plants=60, months=36, seed=8, admin_password=PW)
    return D.build_panel(connect(path))


# ------------------------------------------------------------------ chronological folds
def test_temporal_folds_never_train_on_the_future():
    t = np.repeat(np.arange(48), 5)
    folds = B.temporal_folds(t, first_train_end=24, test_len=6)
    assert len(folds) == 4
    prev_train = 0
    for f in folds:
        assert t[f["train"]].max() < t[f["test"]].min()                         # the strict rule
        assert not set(f["train"]) & set(f["test"])
        assert len(f["train"]) > prev_train
        prev_train = len(f["train"])
    covered = sorted(set(np.concatenate([t[f["test"]] for f in folds])))
    assert covered == list(range(24, 48))                                         # every later month tested exactly once


def test_temporal_folds_edge_cases():
    assert B.temporal_folds(np.arange(10), first_train_end=24) == []
    short = B.temporal_folds(np.repeat(np.arange(30), 2), first_train_end=24, test_len=6)
    assert len(short) == 1 and set(np.repeat(np.arange(30), 2)[short[0]["test"]]) == set(range(24, 30))


def test_cold_start_folds_hold_out_whole_plants():
    est = np.repeat(np.arange(40), 12)
    folds = B.cold_start_folds(est, k=5, seed=1)
    tested = []
    for f in folds:
        assert not set(est[f["train"]]) & set(est[f["test"]])                   # no plant on both sides
        for plant in set(est[f["test"]]):
            assert (est[f["test"]] == plant).sum() == 12                        # all of a plant's months stay together
        tested += list(set(est[f["test"]]))
    assert sorted(tested) == list(range(40))                                      # each plant is held out exactly once
    assert {len(set(est[f["test"]])) for f in folds} == {8}
    again = B.cold_start_folds(est, k=5, seed=1)
    assert all((a["test"] == b["test"]).all() for a, b in zip(folds, again))
    other = B.cold_start_folds(est, k=5, seed=2)
    assert any(len(a["test"]) != len(b["test"]) or (a["test"] != b["test"]).any() for a, b in zip(folds, other))


# ------------------------------------------------------------------ metrics
def test_metrics_hand_computed():
    df = pd.DataFrame({"regulated_kg": [100.0, 200.0, 400.0]})
    df["y"] = np.log(df.regulated_kg)
    m = B.metrics(df, np.log(np.array([110.0, 180.0, 400.0])))
    assert m["n"] == 3 and m["mdape"] == pytest.approx(0.10) and m["mape"] == pytest.approx((0.1 + 0.1 + 0) / 3)
    assert m["rmse_log"] == pytest.approx(np.sqrt(((np.log(1.1)) ** 2 + (np.log(0.9)) ** 2) / 3))
    perfect = B.metrics(df, df.y.values)
    assert perfect["mdape"] == pytest.approx(0, abs=1e-12) and perfect["r2_log"] == pytest.approx(1.0) and perfect["bias"] == pytest.approx(0, abs=1e-12)
    assert B.metrics(df, np.full(3, df.y.mean()))["r2_log"] == pytest.approx(0.0, abs=1e-12)
    assert B.metrics(df, df.y.values + 0.1)["bias"] == pytest.approx(0.1)           # > 0 means over-prediction


# ------------------------------------------------------------------ reference models
def test_persistence_and_sector_median_by_hand():
    df = pd.DataFrame({"est_id": [1, 1, 2, 2], "t": [0, 1, 0, 1], "sector": ["steel", "steel", "cement", "cement"],
                       "production_t": [100.0, 200.0, 100.0, 100.0]})
    df["y"] = np.log([1000.0, 2400.0, 500.0, 600.0])                      # intensities 10, 12, 5, 6 per tonne
    p = M.Persistence().fit(df)
    new = pd.DataFrame({"est_id": [1, 2, 3], "sector": ["steel", "cement", "paper"], "production_t": [50.0, 10.0, 10.0]})
    assert np.exp(p.predict(new)) == pytest.approx([50 * 12, 10 * 6, 10 * np.exp(np.median(np.log([10, 12, 5, 6])))])    # last month; unseen -> fallback
    s = M.SectorMedian().fit(df)
    assert np.exp(s.predict(new.iloc[:2])) == pytest.approx([50 * np.exp(np.median(np.log([10, 12]))), 10 * np.exp(np.median(np.log([5, 6])))])


def test_physics_oracle_hits_the_noise_floor(panel):
    pred = M.PhysicsOracle().fit(panel).predict(panel)
    assert B.metrics(panel, pred)["mdape"] < 0.025                                # only the simulator's measurement noise is left


def test_prior_with_no_errors_is_the_oracle_and_errors_are_deterministic(panel):
    sub = panel.head(300)
    exact = M.PhysicsPrior().predict(sub)
    assert np.allclose(exact, M.PhysicsOracle().predict(sub))
    a, b = M.PhysicsPrior(bias_sd=0.2, seed=4), M.PhysicsPrior(bias_sd=0.2, seed=4)
    assert a.sector_bias == b.sector_bias and np.allclose(a.predict(sub), b.predict(sub))
    assert M.PhysicsPrior(bias_sd=0.2, seed=5).sector_bias != a.sector_bias
    shifted = M.PhysicsPrior(age_slope_err=0.01).predict(sub) - exact
    assert np.allclose(shifted, 0.01 * (sub.age_years.values - 10))
    util = M.PhysicsPrior(util_err=0.1).predict(sub) - exact
    assert np.allclose(util, 0.1 * (1 - np.minimum(sub.utilization.values, 1)) ** 2)


# ------------------------------------------------------------------ learners
def test_zoo_builds_what_is_installed_and_rejects_nonsense():
    assert {"linear", "random_forest"} <= set(M.available_learners())
    zoo = M.make_models(["linear", "persistence", "hybrid_linear", "physics_prior"], fast=True)
    assert list(zoo) == ["linear", "persistence", "hybrid_linear", "physics_prior"] and isinstance(zoo["hybrid_linear"], M.HybridModel)
    with pytest.raises(KeyError):
        M.make_models(["quantum_forest"])


@pytest.mark.parametrize("name", M.available_learners())
def test_each_learner_fits_predicts_and_is_deterministic(panel, name):
    train, test = panel[panel.t < 24], panel[panel.t >= 24].head(200)
    a = M.make_models([name], fast=True, seed=1)[name].fit(train).predict(test)
    b = M.make_models([name], fast=True, seed=1)[name].fit(train).predict(test)
    assert a.shape == (200,) and np.isfinite(a).all() and np.allclose(a, b)


def test_driver_models_ignore_consumption_columns(panel):
    train, test = panel[panel.t < 24], panel[panel.t >= 24].head(150)
    m = M.make_models(["linear"], fast=True)["linear"].fit(train)
    tampered = test.assign(log_electricity=999.0, log_fuel=-5.0, regulated_kg=1.0, total_kg=1.0, y=0.0, electricity_kg=1.0, fuel_kg=1.0)
    assert np.allclose(m.predict(test), m.predict(tampered))                       # nothing about the answer can leak in


def test_learners_beat_the_naive_sector_average(panel):
    res, _ = B.run_backtest(panel, M.make_models(["linear", "lightgbm" if "lightgbm" in M.available_learners() else "random_forest", "sector_median"], fast=True),
                            B.temporal_folds(panel.t, first_train_end=24, test_len=6))
    lb = B.leaderboard(res)
    assert lb.mdape.drop("sector_median").max() < lb.loc["sector_median", "mdape"]


@pytest.mark.skipif("lightgbm" not in M.available_learners(), reason="lightgbm not installed")
def test_a_physics_prior_rescues_trees_on_unseen_plants(panel):
    """The Phase 2 finding: trees given only ~50 distinct plants memorise them. A physics prior cures that, even a wrong one."""
    folds = B.cold_start_folds(panel.est_id, k=4)
    bad_twin = M.PhysicsPrior(bias_sd=0.2, age_slope_err=0.006, util_err=0.15, temp_err=0.06, seed=3)
    plain, _ = B.run_backtest(panel, M.make_models(["lightgbm"], fast=True), folds)
    hybrid, _ = B.run_backtest(panel, M.make_models(["hybrid_lightgbm"], fast=True, prior=bad_twin), folds)
    prior_only, _ = B.run_backtest(panel, M.make_models(["physics_prior"], prior=bad_twin), folds)
    p, h, o = (B.leaderboard(x).mdape.iloc[0] for x in (plain, hybrid, prior_only))
    assert h < p / 2 and h < o / 3


# ------------------------------------------------------------------ the harness
def test_backtest_output_shapes_and_out_of_fold_hygiene(panel):
    folds = B.temporal_folds(panel.t, first_train_end=24, test_len=6)
    res, oof = B.run_backtest(panel, M.make_models(["linear", "sector_median"], fast=True), folds)
    assert len(res) == 2 * len(folds) and set(res.model) == {"linear", "sector_median"}
    assert oof["linear"][panel.t < 24].isna().all() and oof["linear"][panel.t >= 24].notna().all()   # only ever predicts held-out rows
    lb = B.leaderboard(res)
    assert list(lb.mdape) == sorted(lb.mdape) and (lb.folds == len(folds)).all()
    res2, oof2 = B.run_backtest(panel, M.make_models(["linear", "sector_median"], fast=True), folds)
    assert res.equals(res2) and oof.equals(oof2)
