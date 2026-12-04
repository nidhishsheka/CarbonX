import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
import simulate_ops as SO  # noqa: E402

from app.db import connect  # noqa: E402
from app.intelligence import dataset as D  # noqa: E402
from app.intelligence import ensemble as E  # noqa: E402
from app.intelligence import evaluation as EV  # noqa: E402
from app.intelligence import models as M  # noqa: E402
from app.intelligence import scoring as S  # noqa: E402
from app.intelligence import uncertainty as U  # noqa: E402

PW = "a-long-admin-pass"


class Mean:
    """Trivial point model: predicts the training mean."""
    def fit(self, df):
        self.m = df["y"].mean()
        return self

    def predict(self, df):
        return np.full(len(df), self.m)


class Spy:
    """Records what it was trained on; predicts the training mean."""
    log = []

    def __init__(self, tag=""):
        self.tag = tag

    def fit(self, df):
        Spy.log.append({"tag": self.tag, "tmax": int(df.t.max()), "tmin": int(df.t.min()), "plants": set(df.est_id), "n": len(df)})
        self.m = df["y"].mean()
        return self

    def predict(self, df):
        return np.full(len(df), self.m)


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("mon") / "lab.db")
    SO.build(path, plants=40, months=48, seed=12, degraded=6, degradation_range=(0.18, 0.30), admin_password=PW)
    return path


@pytest.fixture(scope="module")
def panel(lab):
    return D.build_panel(connect(lab))


# ------------------------------------------------------------------ conformal arithmetic
def test_conformal_quantile_by_hand():
    s = np.arange(1, 10)                                   # n = 9
    assert U.conformal_quantile(s, 0.2) == 8               # ceil(10 * 0.8) = 8th smallest
    assert U.conformal_quantile(s, 0.5) == 5               # ceil(10 * 0.5) = 5th
    assert U.conformal_quantile(s[::-1], 0.2) == 8         # order does not matter
    assert U.conformal_quantile([3.0, 1.0], 0.05) == 3.0   # k > n -> the largest
    assert U.conformal_quantile([], 0.2) == 0.0


def test_split_by_time_leaves_no_overlap(panel):
    train, calib = U.split_by_time(panel[panel.t < 30], 6)
    assert train.t.max() == 23 and calib.t.min() == 24 and calib.t.max() == 29 and len(train) + len(calib) == (panel.t < 30).sum()


def test_split_conformal_hits_its_nominal_coverage_on_exchangeable_data():
    rng = np.random.default_rng(0)
    mk = lambda n: pd.DataFrame({"y": rng.normal(0, 1, n), "t": np.arange(n)})
    train, calib, test = mk(500), mk(2000), mk(20000)
    for alpha in (0.1, 0.2, 0.5):
        lo, hi, _ = U.SplitConformal(Mean(), alpha=alpha).fit(train, calib).predict_interval(test)
        cov = U.interval_metrics(test, lo, hi)["coverage"]
        assert abs(cov - (1 - alpha)) < 0.02


def test_interval_metrics_by_hand():
    df = pd.DataFrame({"y": np.log([100.0, 100.0, 100.0, 100.0])})
    lo, hi = np.log([90.0, 105.0, 80.0, 99.0]), np.log([110.0, 120.0, 95.0, 120.0])
    m = U.interval_metrics(df, lo, hi)
    assert m["coverage"] == 0.5 and m["above"] == 0.25 and m["below"] == 0.25
    assert m["width_pct"] == pytest.approx(np.mean([110 / 90 - 1, 120 / 105 - 1, 95 / 80 - 1, 120 / 99 - 1]))


@pytest.mark.parametrize("kind", ["gbm", "linear"])
def test_quantile_intervals_are_ordered_and_roughly_calibrated(panel, kind):
    if kind == "gbm":
        pytest.importorskip("lightgbm")
    prior = M.PhysicsPrior()
    train, calib = U.split_by_time(panel[panel.t < 30], 6)
    q = U.QuantileInterval(kind=kind, prior=prior, n_estimators=80).fit(train, calib)
    test = panel[(panel.t >= 30) & (panel.t < 36)]
    lo, hi, mid = q.predict_interval(test)
    assert (lo <= mid + 1e-9).all() and (mid <= hi + 1e-9).all() and np.isfinite(q.q)
    assert 0.6 < U.interval_metrics(test, lo, hi)["coverage"] <= 1.0


# ------------------------------------------------------------------ ensemble
def test_stacked_weights_are_a_distribution_favour_the_better_model_and_never_lose_to_it(panel):
    make = lambda: M.make_models(["physics", "sector_median"])
    ens = E.StackedEnsemble(make, val="time").fit(panel)
    w = ens.weights_
    assert set(w) == {"physics", "sector_median"} and all(v >= 0 for v in w.values()) and sum(w.values()) == pytest.approx(1.0)
    assert w["physics"] > 0.8 > w["sector_median"]
    inner, val = ens._split(panel)                                              # the same held-out slice the weights were learned on
    preds = {n: m.fit(inner).predict(val) for n, m in make().items()}
    rmse = lambda p: float(np.sqrt(np.mean((p - val["y"].values) ** 2)))
    blend = sum(w[n] * preds[n] for n in preds)
    assert rmse(blend) <= min(rmse(p) for p in preds.values()) + 1e-3          # NNLS optimum can't be worse than the best single member
    assert np.allclose(ens.predict(panel.head(50)), sum(w[n] * p for n, p in ens.predict_members(panel.head(50)).items()))


def test_validation_slice_is_held_out_from_the_inner_fit(panel):
    Spy.log.clear()
    E.StackedEnsemble(lambda: {"a": Spy("a")}, val="time", val_months=6).fit(panel[panel.t < 30])
    inner, full = Spy.log[0], Spy.log[1]
    assert inner["tmax"] == 23 and full["tmax"] == 29                               # inner fit never sees the last 6 months; the refit does

    Spy.log.clear()
    ens = E.StackedEnsemble(lambda: {"a": Spy("a")}, val="plants", val_plant_share=0.25, seed=3)
    ens.fit(panel)
    inner, full = Spy.log[0], Spy.log[1]
    assert len(inner["plants"]) == 30 and len(full["plants"]) == 40                 # a quarter of the plants are never seen by the inner fit


def test_each_fit_uses_fresh_models_and_the_mean_ensemble_averages(panel):
    built = []

    def make():
        built.append(1)
        return {"p": M.make_models(["physics"])["physics"], "s": M.make_models(["sector_median"])["sector_median"]}
    E.StackedEnsemble(make).fit(panel.head(400))
    assert len(built) == 2                                                          # once for the validation fit, once for the refit
    mean = E.MeanEnsemble(make).fit(panel.head(400))
    sub = panel.head(30)
    assert np.allclose(mean.predict(sub), np.mean([m.predict(sub) for m in mean.models_.values()], axis=0))


# ------------------------------------------------------------------ monitoring statistics
def test_robust_sigma_matches_the_sd_and_resists_outliers():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.05, 20000)
    assert S.robust_sigma(x) == pytest.approx(0.05, rel=0.03)
    dirty = np.concatenate([x[:19000], np.full(1000, 5.0)])                         # 5% wild values
    assert S.robust_sigma(dirty) == pytest.approx(0.05, rel=0.15) and np.std(dirty) > 1.0


def frame_for(resid_by_month, sigma=0.03, est=1):
    n = len(resid_by_month)
    resid = np.asarray(resid_by_month, dtype=float)
    pred = np.full(n, np.log(1000.0))
    return pd.DataFrame({"est_id": est, "t": np.arange(n), "y": pred + resid, "regulated_kg": 1000 * np.exp(resid), "pred": pred,
                         "lo": pred - 0.05, "hi": pred + 0.05, "sigma": sigma})


def test_excess_and_outside_by_hand():
    a = S.annotate(frame_for([np.log(1.18), np.log(0.9), 0.0]))
    assert a.excess.tolist() == pytest.approx([0.18, -0.10, 0.0]) and a.expected_kg.tolist() == pytest.approx([1000.0] * 3)
    assert a.outside.tolist() == [True, True, False]


@pytest.mark.parametrize("resid,sigma,expect", [
    ([np.log(1.12)] * 4, 0.03, [False, False, True, True]),        # material and clear, but only once a full window exists
    ([np.log(1.05)] * 4, 0.01, [False] * 4),                       # clear but not material (< 8%)
    ([np.log(1.12)] * 4, 0.40, [False] * 4),                       # material but buried in noise
    ([np.log(0.85)] * 4, 0.03, [False] * 4),                       # a plant doing BETTER than expected is not flagged
    ([0.0, 0.0, np.log(1.5), 0.0, 0.0], 0.03, [False] * 5),       # one wild month is not a sustained plant-level signal
    (np.log([1.0, 1.0, 1.07, 1.14, 1.2, 1.2]), 0.03, [False, False, False, False, True, True])])   # a ramping drift is caught as it takes hold
def test_plant_flag_needs_a_material_and_statistically_clear_sustained_excess(resid, sigma, expect):
    assert S.annotate(frame_for(resid, sigma)).flag.tolist() == expect


def test_flags_are_computed_per_plant_not_across_plants():
    a = S.annotate(pd.concat([frame_for([np.log(1.2)] * 4, est=1), frame_for([0.0] * 4, est=2)]))
    assert a[a.est_id == 1].flag.tolist() == [False, False, True, True] and not a[a.est_id == 2].flag.any()


# ------------------------------------------------------------------ rolling-origin scoring
def test_scoring_only_ever_trains_on_the_past(panel):
    Spy.log.clear()
    S.rolling_expected(panel, lambda: Spy("m"), first_origin=24, step=6, quarantine=False)
    origins = [24, 30, 36, 42]
    fits = [f for f in Spy.log]
    # each origin: a fit on the calibration-free part, then a refit on all history; neither may reach the origin month
    assert [f["tmax"] for f in fits[0::2]] == [o - 7 for o in origins] and [f["tmax"] for f in fits[1::2]] == [o - 1 for o in origins]


def test_scored_rows_cover_exactly_the_months_after_burn_in(panel):
    sc = S.rolling_expected(panel, lambda: M.make_models(["hybrid_linear"])["hybrid_linear"], quarantine=False)
    assert sc.t.min() == 24 and sc.t.max() == 47 and len(sc) == 40 * 24 and not sc.duplicated(["est_id", "t"]).any()
    assert {"expected_kg", "lo_kg", "hi_kg", "excess", "flag", "excess_roll"} <= set(sc.columns)
    assert (sc.lo_kg <= sc.expected_kg).all() and (sc.expected_kg <= sc.hi_kg).all()


class Logged:
    """Delegates to hybrid_linear but records exactly which (plant, month) rows it was trained on."""
    log = []

    def __init__(self):
        self.inner = M.make_models(["hybrid_linear"])["hybrid_linear"]

    def fit(self, df):
        Logged.log.append((int(df.t.max()), set(zip(df.est_id, df.t))))
        self.inner.fit(df)
        return self

    def predict(self, df):
        return self.inner.predict(df)


def test_quarantine_keeps_a_flagged_plants_bad_months_out_of_later_training(lab, panel):
    truth = EV.degradation_truth(connect(lab))
    periods = sorted(panel.period.unique())
    start = {r.est_id: periods.index(r.start_period) for r in truth.itertuples()}

    def training_sets(quarantine):
        Logged.log.clear()
        S.rolling_expected(panel, Logged, quarantine=quarantine)
        return {tmax: rows for tmax, rows in Logged.log if tmax in (23, 29, 35, 41)}    # the full-history refits at origins 24, 30, 36, 42

    kept, quarantined = training_sets(False), training_sets(True)
    assert all(len(kept[m]) == 40 * (m + 1) for m in kept)                               # without quarantine: every row from the past
    removed = {m: kept[m] - quarantined[m] for m in kept}
    assert sum(len(r) for r in removed.values()) > 0 and quarantined[23] == kept[23]    # nothing is banned before any window has been scored
    for m, rows in removed.items():
        assert {e for e, _ in rows} - set(start) <= set() or len({e for e, _ in rows} - set(start)) <= 1   # (almost) only truly degrading plants
        assert all(t >= start[e] - 2 for e, t in rows if e in start)                     # and only their drifted months, not their clean history
    assert not any(quarantined[m] - kept[m] for m in kept)                               # it only ever removes rows


def test_monitoring_catches_the_injected_drifts_and_stays_quiet_otherwise(lab, panel):
    sc = S.rolling_expected(panel, lambda: M.make_models(["hybrid_linear"])["hybrid_linear"], quarantine=True)
    truth = EV.degradation_truth(connect(lab))
    ev = EV.evaluate_detection(sc, truth, sorted(panel.period.unique()))
    assert ev["degraded_plants"] == 6 and ev["recall"] >= 0.8 and ev["false_alarm_plants"] <= 1
    assert 0.65 < (~sc.outside).mean() <= 1.0                                       # intervals roughly honest out of time


# ------------------------------------------------------------------ evaluation against the truth
def test_detection_scoring_by_hand():
    periods = [f"2026-{m:02d}" for m in range(1, 13)]
    truth = pd.DataFrame({"est_id": [1, 2], "start_period": ["2026-03", "2026-03"], "magnitude": [0.2, 0.2]})
    rows = []
    for est in (1, 2, 3, 4, 5):
        for t in range(12):
            rows.append({"est_id": est, "t": t, "flag": (est == 1 and t == 5) or (est == 4 and t == 9)})
    ev = EV.evaluate_detection(pd.DataFrame(rows), truth, periods, horizon=8)
    assert ev["detected"] == 1 and ev["recall"] == 0.5 and ev["median_delay_months"] == 3          # est 1 flagged at t=5, drift began t=2
    assert ev["healthy_plants"] == 3 and ev["false_alarm_plants"] == 1 and ev["false_alarm_rate"] == pytest.approx(1 / 3)
    late = pd.DataFrame(rows).assign(flag=lambda d: (d.est_id == 2) & (d.t == 11))
    assert EV.evaluate_detection(late, truth, periods, horizon=8)["detected"] == 0                  # outside the horizon does not count


def test_only_the_evaluation_module_may_read_the_simulator_truth():
    import glob
    for f in glob.glob("app/intelligence/*.py"):
        text = open(f).read()
        if f.endswith("evaluation.py") or f.endswith("dataset.py"):
            continue
        assert "Sim_" not in text, f
