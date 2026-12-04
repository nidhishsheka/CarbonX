"""Windows, chronological backtest (leakage tests included), the service, and the web page."""
import json
import os
import shutil
import sqlite3
import time

import numpy as np
import pytest

import simulate_ops as SO
from app import create_app
from app.auth import create_user
from app.db import connect
from app.intelligence import dataset as D
from app.neural import backtest as BT
from app.neural import windows as WN
from app.services import neural as svc

PW = "x" * 12


@pytest.fixture(scope="module")
def lab_path(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("nn") / "lab.db")
    SO.build(path, plants=40, months=48, seed=3, force=True, admin_password="admin-pass-123")
    c = connect(path)
    create_user(c, "boss", "password123", role="admin")
    est = c.execute("SELECT est_id FROM Establishment ORDER BY est_id LIMIT 1").fetchone()[0]
    create_user(c, "plantco", "password123", role="company", est_id=est)
    c.commit()
    c.close()
    return path


@pytest.fixture(scope="module")
def panel(lab_path):
    return D.build_panel(connect(lab_path))


@pytest.fixture(scope="module")
def W(panel):
    return WN.make_windows(panel)


# ----------------------------------------------------------------------------------------------------- windows
def test_window_shapes_and_counts(W, panel):
    n_plants = panel.est_id.nunique()
    assert W.X.shape == (n_plants * (48 - WN.WINDOW), WN.WINDOW, len(WN.STEP_FEATURES))
    assert W.K.shape[1] == len(WN.KNOWN_FEATURES) and W.y.shape == (len(W), 1)
    assert W.target_t.min() == WN.WINDOW and W.target_t.max() == 47


def test_target_is_the_change_in_log_emissions_from_the_independent_panel(W, panel):
    i = 123
    est, t = int(W.est_id[i]), int(W.target_t[i])
    g = panel[panel.est_id == est].set_index("t")
    assert W.y[i, 0] == pytest.approx(g.loc[t, "y"] - g.loc[t - 1, "y"])
    assert W.last_y[i] == pytest.approx(g.loc[t - 1, "y"]) and W.levels(W.y)[i] == pytest.approx(g.loc[t, "y"])
    # y_rel of the newest window month is 0 and of the oldest is y[t-12] - y[t-1]
    assert W.X[i, -1, 0] == 0.0 and W.X[i, 0, 0] == pytest.approx(g.loc[t - WN.WINDOW, "y"] - g.loc[t - 1, "y"])
    assert W.target_period[i] == g.loc[t, "period"]


def test_inputs_use_only_months_up_to_the_origin(W, panel):
    """Rewrite everything from the target month onwards: the window must not change."""
    i = 200
    est, t = int(W.est_id[i]), int(W.target_t[i])
    p2 = panel.copy()
    late = (p2.est_id == est) & (p2.t >= t)
    for c in ("y", "log_production", "utilization", "avg_temp_c", "renewable_share"):          # realised quantities; planned ones are known in advance by design
        p2.loc[late, c] = p2.loc[late, c] + 5.0
    W2 = WN.make_windows(p2)
    j = int(np.where((W2.est_id == est) & (W2.target_t == t))[0][0])
    assert np.allclose(W2.X[j, :, 1:], W.X[i, :, 1:]) and np.allclose(W2.X[j, :, 0] - W2.X[j, -1, 0], W.X[i, :, 0])
    assert np.allclose(W2.K[j], W.K[i])                                             # known covariates are not the actual next month


def test_known_covariates_exclude_realised_next_month_quantities():
    for name in WN.KNOWN_FEATURES:
        assert not any(bad in name for bad in ("log_production", "temp", "renewable", "electric", "fuel", "emission", "regulated"))


def test_plants_with_gaps_or_too_little_history_are_skipped(panel):
    p2 = panel[~((panel.est_id == panel.est_id.iloc[0]) & (panel.t == 20))]
    W2 = WN.make_windows(p2)
    assert panel.est_id.iloc[0] not in set(W2.est_id.tolist())
    with pytest.raises(ValueError):
        WN.make_windows(panel[panel.t < 10])
    with pytest.raises(ValueError):
        WN.make_windows(panel.iloc[0:0])


def test_scaler_fits_on_train_only_and_inverts(W):
    tr = W.take(W.target_t < 30)
    sc = WN.Scaler().fit(tr.X, tr.K, tr.y)
    Z = sc.x(tr.X).reshape(-1, tr.X.shape[-1])
    assert np.allclose(Z.mean(0), 0, atol=1e-9) and np.allclose(Z.std(0), 1, atol=1e-6)
    assert not np.allclose(sc.x(W.X).reshape(-1, W.X.shape[-1]).mean(0), 0, atol=1e-6)    # later data is NOT re-centred
    assert np.allclose(sc.y_inv(sc.y(tr.y)), tr.y) and np.allclose(sc.width_inv(2.0), 2.0 * sc.ys)
    const = WN.Scaler().fit(np.ones((5, 3, 2)), np.ones((5, 2)), np.ones((5, 1)))
    assert np.isfinite(const.x(np.ones((1, 3, 2)))).all() and const.ys == 1.0


# ----------------------------------------------------------------------------------------------------- folds & metrics
def test_folds_are_chronological_disjoint_and_ordered(W):
    folds = BT.make_folds(W.target_t, 3, 6, 6)
    assert len(folds) == 3 and folds[-1]["test"][1] == 48
    for f in folds:
        assert f["train"][1] == f["val"][0] and f["val"][1] == f["test"][0] and f["train"][0] < f["train"][1]
    for a, b in zip(folds, folds[1:]):
        assert a["test"][1] == b["test"][0]
    with pytest.raises(ValueError):
        BT.make_folds(W.target_t, 9, 6, 6)


def test_metrics_hand_computed():
    class Wd:
        y = np.array([[0.0], [0.1], [0.2], [-0.1]])
    pred = np.array([[0.1], [0.1], [0.0], [-0.1]])
    m = BT.metrics(pred, Wd, lo=np.array([[-0.1], [0.0], [0.1], [-0.2]]), hi=np.array([[0.2], [0.2], [0.3], [-0.15]]))
    assert m["mae"] == pytest.approx((0.1 + 0 + 0.2 + 0) / 4) and m["rmse"] == pytest.approx(np.sqrt((0.01 + 0.04) / 4))
    assert m["bias"] == pytest.approx((0.1 + 0 - 0.2 + 0) / 4) and m["coverage"] == pytest.approx(0.75)
    assert m["interval_width"] == pytest.approx((0.3 + 0.2 + 0.2 + 0.05) / 4)


def test_dm_test_known_values():
    a = np.array([0.5, 0.6, 0.55, 0.62])
    b = np.array([0.4, 0.5, 0.45, 0.52])
    d = BT.dm_test(a, b)
    assert d["mean_diff"] == pytest.approx(0.1) and d["months"] == 4 and np.isnan(d["t"])          # identical differences: sd = 0
    d2 = BT.dm_test(a, b + np.array([0, 0.01, -0.01, 0.0]))
    assert d2["mean_diff"] == pytest.approx(0.1) and d2["t"] > 5
    assert BT.dm_test(b, a)["mean_diff"] < 0 and len(BT.dm_test([1.0], [2.0])) == 3


def test_seasonal_naive_and_persistence_references(W):
    te = W.take(W.target_t >= 40)
    assert np.allclose(BT.seasonal_naive_delta(te).ravel(), te.X[:, 0, 0])
    i = 17
    est, t = int(te.est_id[i]), int(te.target_t[i])
    full = W.take((W.est_id == est))
    y_t = float(te.last_y[i])
    y_year_ago = float(full.last_y[full.target_t == t - 11][0])
    assert BT.seasonal_naive_delta(te)[i, 0] == pytest.approx(y_year_ago - y_t)


def test_ridge_picks_an_alpha_on_validation_and_beats_persistence(W):
    f = BT.make_folds(W.target_t)[-1]
    tr, va, te = BT._block(W, f["train"]), BT._block(W, f["val"]), BT._block(W, f["test"])
    sc = WN.Scaler().fit(tr.X, tr.K, tr.y)
    m, alpha = BT.fit_ridge(sc, tr, va)
    assert alpha in BT.RIDGE_GRID
    assert BT.metrics(BT.ridge_predict(m, sc, te), te)["mae"] < 0.6 * BT.metrics(np.zeros((len(te), 1)), te)["mae"]


# ------------------------------------------------------------------------------------------------------ the backtest
@pytest.fixture(scope="module")
def result(W):
    return BT.run_backtest(W, hidden=8, epochs=10, n_seeds=1, n_folds=3)


def test_backtest_structure_and_sanity(result, W):
    r = result
    assert set(r["pooled"]) == {"persistence", "seasonal_naive", "ridge", "lstm", "gru", "tft"}
    assert len(r["folds"]) == 3 and sum(f["n_test"] for f in r["folds"]) == r["pooled"]["ridge"]["n"]
    assert r["pooled"]["persistence"]["skill_vs_persistence"] == 0.0
    assert r["pooled"]["ridge"]["mae"] < r["pooled"]["seasonal_naive"]["mae"] < r["pooled"]["persistence"]["mae"]
    for k in ("lstm", "gru", "tft"):
        assert r["pooled"][k]["mae"] < 0.8 * r["pooled"]["persistence"]["mae"], k                      # they learn
    assert 0.5 < r["pooled"]["tft"]["coverage"] < 0.95
    assert len(r["months"]) == 18 and all(len(v) == 18 for v in r["monthly_mae"].values())
    assert set(r["interpretability"]["variable_selection"]) == set(WN.STEP_FEATURES)
    assert len(r["interpretability"]["attention_by_lag"]) == WN.WINDOW
    assert abs(sum(r["interpretability"]["attention_by_lag"]) - 1.0) < 1e-6
    json.dumps(svc.clean(r), allow_nan=False)


def test_each_fold_scores_only_months_after_its_training_months(result):
    prev = -1
    for f in result["folds"]:
        assert f["train_months"][1] <= f["val_months"][0] < f["test_months"][0] and f["test_months"][0] > prev
        prev = f["test_months"][0]


def test_backtest_is_deterministic(W):
    a = BT.run_backtest(W, hidden=6, epochs=3, n_seeds=1, n_folds=2, kinds=("gru",))
    b = BT.run_backtest(W, hidden=6, epochs=3, n_seeds=1, n_folds=2, kinds=("gru",))
    assert a["pooled"]["gru"]["mae"] == b["pooled"]["gru"]["mae"]


def test_earlier_folds_do_not_change_when_the_future_changes(lab_path, W):
    """Corrupt every month from the LAST fold's test period onward. Folds 0 and 1 end before that, so their results must be
    bit-identical; only fold 2 may differ. This is the test that catches look-ahead through scalers, early stopping or windows."""
    base = BT.run_backtest(W, hidden=6, epochs=4, n_seeds=1, n_folds=3, kinds=("gru",))
    cut = BT.make_folds(W.target_t, 3)[-1]["test"][0]
    panel = D.build_panel(connect(lab_path))
    late = panel.t >= cut
    for c in ("y", "log_production", "utilization", "renewable_share"):
        panel.loc[late, c] = panel.loc[late, c] + 3.0
    W2 = WN.make_windows(panel)
    # last_y of corrupted months shifts, but the TARGET of folds 0/1 sits before cut, so all their windows are untouched
    again = BT.run_backtest(W2, hidden=6, epochs=4, n_seeds=1, n_folds=3, kinds=("gru",))
    for k in (0, 1):
        assert again["folds"][k]["metrics"]["gru"]["mae"] == base["folds"][k]["metrics"]["gru"]["mae"]
        assert again["folds"][k]["metrics"]["ridge"]["mae"] == base["folds"][k]["metrics"]["ridge"]["mae"]
    assert again["folds"][2]["metrics"]["ridge"]["mae"] != base["folds"][2]["metrics"]["ridge"]["mae"]


def test_backtest_refuses_tiny_folds(W):
    with pytest.raises(ValueError):
        BT.run_backtest(W.take(W.est_id < W.est_id.min() + 1), n_folds=3)


def test_scaling_study_shapes(W):
    out = BT.scaling_study(W, sizes=(10, 20, 999), hidden=6, epochs=3)
    assert [o["plants"] for o in out] == [10, 20] and all(o["ridge_mae"] > 0 and o["neural_mae"] > 0 for o in out)


# ----------------------------------------------------------------------------------------------- service and pages
def client(path, user=None):
    app = create_app({"DATABASE": path, "TESTING": True, "CSRF_ENABLED": False})
    c = app.test_client()
    if user:
        assert c.post("/login", data={"username": user, "password": "password123"}).status_code == 302
    return c


def test_run_lab_is_strict_json_and_fingerprint_detects_changes(lab_path, tmp_path):
    path = str(tmp_path / "copy.db")
    shutil.copy(lab_path, path)
    conn = connect(path)
    res = svc.run_lab(conn, "quick")
    json.dumps(res, allow_nan=False)
    assert res["available"] and res["plants"] == 40 and res["fingerprint"] == svc.fingerprint(conn)
    with open(svc.cache_path(path), "w") as f:
        json.dump(res, f)
    got, stale = svc.load_cached(path, conn)
    assert got["fingerprint"] == res["fingerprint"] and not stale
    conn.execute("UPDATE Ops_Period SET production_t = production_t + 1 WHERE ops_id = (SELECT MIN(ops_id) FROM Ops_Period)")
    conn.commit()
    assert svc.load_cached(path, conn)[1] is True
    with pytest.raises(ValueError):
        svc.run_lab(conn, "nope")
    assert svc.load_cached(str(tmp_path / "missing.db"))[0] is None


def test_background_job_runs_once_and_writes_the_cache(lab_path, tmp_path, monkeypatch):
    path = str(tmp_path / "job.db")
    shutil.copy(lab_path, path)
    monkeypatch.setitem(svc.PRESETS, "tiny", {"hidden": 4, "epochs": 2, "n_seeds": 1, "n_folds": 2, "scaling": False})
    started, st = svc.start(path, "tiny")
    assert started and st["state"] == "running"
    again, _ = svc.start(path, "tiny")
    assert not again
    for _ in range(300):
        if svc.status()["state"] != "running":
            break
        time.sleep(0.2)
    assert svc.status()["state"] == "done"
    assert svc.load_cached(path)[0]["preset"] == "tiny"
    with pytest.raises(ValueError):
        svc.start(path, "bogus")


def test_job_reports_errors_instead_of_dying(tmp_path):
    empty = str(tmp_path / "empty.db")
    import seed
    seed.build(empty, demo=False, admin_password=PW)
    svc._job(empty, "quick")
    st = svc.status()
    assert st["state"] == "error" and "plant-month" in st["error"]


def test_page_api_and_access_control(lab_path, tmp_path):
    path = str(tmp_path / "web.db")
    shutil.copy(lab_path, path)
    conn = connect(path)
    res = svc.run_lab(conn, "quick")
    with open(svc.cache_path(path), "w") as f:
        json.dump(res, f)
    admin, plant, anon = client(path, "boss"), client(path, "plantco"), client(path)
    page = admin.get("/neural")
    html = page.get_data(as_text=True)
    assert page.status_code == 200 and "Neural Forecasting Lab" in html and "Scoreboard" in html and "NaN" not in html
    assert "What the TFT-lite listened to" in html and 'href="/neural"' in html
    assert anon.get("/neural").status_code in (302, 401) and plant.get("/neural").status_code == 403
    assert anon.get("/api/v1/neural").status_code == 401 and plant.get("/api/v1/neural").status_code == 403
    assert plant.post("/api/v1/neural/run", json={"preset": "quick"}).status_code == 403
    j = admin.get("/api/v1/neural").get_json()
    assert j["result"]["available"] and j["stale"] is False and "state" in j["job"]
    assert admin.post("/api/v1/neural/run", json={"preset": "bogus"}).status_code == 400
    assert admin.post("/neural/run", data={"preset": "bogus"}).status_code == 400


def test_page_without_results_or_data(tmp_path):
    import seed
    path = str(tmp_path / "bare.db")
    seed.build(path, demo=True, admin_user="admin", admin_password="admin-pass-123")
    c = create_app({"DATABASE": path, "TESTING": True, "CSRF_ENABLED": False}).test_client()
    c.post("/login", data={"username": "admin", "password": "admin-pass-123"})
    html = c.get("/neural").get_data(as_text=True)
    assert "No plant operating records yet" in html


def test_csrf_is_enforced_on_the_run_button(lab_path, tmp_path):
    path = str(tmp_path / "csrf.db")
    shutil.copy(lab_path, path)
    app = create_app({"DATABASE": path, "TESTING": True, "CSRF_ENABLED": True})
    c = app.test_client()
    page = c.get("/login").get_data(as_text=True)
    import re
    tok = re.search(r'name="csrf_token" value="([^"]+)"', page).group(1)
    c.post("/login", data={"username": "boss", "password": "password123", "csrf_token": tok})
    assert c.post("/neural/run", data={"preset": "quick"}).status_code == 400


def test_scalers_ridge_and_early_stopping_only_ever_see_earlier_blocks(W, monkeypatch):
    """Spy on what each fit receives: training windows must end before validation windows, which must end before the test block."""
    seen = {"ridge": [], "neural": [], "scaler": []}
    real_fit_ridge, real_train = BT.fit_ridge, BT.train_neural
    real_scaler_fit = WN.Scaler.fit

    def spy_ridge(sc, tr, va):
        seen["ridge"].append((tr.target_t.max(), va.target_t.min(), va.target_t.max()))
        return real_fit_ridge(sc, tr, va)

    def spy_train(kind, sc, tr, va, *a, **k):
        seen["neural"].append((tr.target_t.max(), va.target_t.min(), va.target_t.max()))
        return real_train(kind, sc, tr, va, *a, **k)

    def spy_scaler(self, X, K, y):
        seen["scaler"].append(len(X))
        return real_scaler_fit(self, X, K, y)
    monkeypatch.setattr(BT, "fit_ridge", spy_ridge)
    monkeypatch.setattr(BT, "train_neural", spy_train)
    monkeypatch.setattr(WN.Scaler, "fit", spy_scaler)
    r = BT.run_backtest(W, hidden=4, epochs=2, n_seeds=1, n_folds=3, kinds=("gru",))
    for key in ("ridge", "neural"):
        assert len(seen[key]) == 3
        for (tr_hi, va_lo, va_hi), f in zip(seen[key], r["folds"]):
            assert tr_hi < f["val_months"][0] <= va_lo and va_hi < f["test_months"][0]
    for n, f in zip(seen["scaler"], r["folds"]):
        assert n == f["n_train"]                                                    # scaler saw exactly the training windows


def test_missing_planned_utilization_falls_back_to_actual_and_windows_are_finite(panel):
    p = panel.copy()
    p["planned_utilization"] = np.nan
    W = WN.make_windows(p)
    assert np.isfinite(W.K).all() and np.isfinite(W.X).all()


def test_ridge_choice_minimises_validation_error(panel):
    from sklearn.linear_model import Ridge
    W = WN.make_windows(panel)
    f = BT.make_folds(W.target_t)[0]
    tr, va = BT._block(W, f["train"]), BT._block(W, f["val"])
    sc = WN.Scaler().fit(tr.X, tr.K, tr.y)
    _, alpha = BT.fit_ridge(sc, tr, va)
    errs = {a: np.mean((Ridge(alpha=a).fit(BT._flat(sc, tr), sc.y(tr.y).ravel()).predict(BT._flat(sc, va)) - sc.y(va.y).ravel()) ** 2)
            for a in BT.RIDGE_GRID}
    assert errs[alpha] == min(errs.values())


def test_diebold_mariano_statistic_hand_computed():
    r = BT.dm_test([3.0, 1.0, 2.0, 4.0], [1.0, 1.0, 1.0, 1.0])                # d = 2, 0, 1, 3: mean 1.5, sd sqrt(5/3)
    assert r["mean_diff"] == pytest.approx(1.5) and r["months"] == 4
    assert r["t"] == pytest.approx(1.5 / (np.sqrt(5 / 3) / 2))
    assert np.isnan(BT.dm_test([1, 1, 1], [0, 0, 0])["t"])                      # constant gap: no variance to test against


def test_seed_ensemble_averages_the_members(panel):
    W = WN.make_windows(panel)
    one = BT.run_backtest(W, hidden=5, epochs=3, n_seeds=1, n_folds=1, kinds=("gru",))
    two = BT.run_backtest(W, hidden=5, epochs=3, n_seeds=2, n_folds=1, kinds=("gru",))
    assert one["pooled"]["gru"]["mae"] != two["pooled"]["gru"]["mae"]
