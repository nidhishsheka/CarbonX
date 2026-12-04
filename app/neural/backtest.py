"""Rolling-origin chronological backtest: neural sequence models against a strong linear baseline and two naive forecasts.

A backtest is only honest if the model never sees the future. Each fold:
    train   windows whose TARGET month precedes (test start - validation length)
    val     the next `val_len` target months: used ONLY for early stopping / the ridge penalty
    test    the following `test_len` target months: scored once, never touched during fitting
Scalers are fitted on the train block. Folds roll forward in time (no shuffling, no random K-fold).

Comparators:
    persistence     next month = this month (delta 0)
    seasonal naive  next month's change = the change a year ago implied by the window (y[s-11] - y[s])
    ridge           linear model on the flattened window + known covariates (this is the number the neural models must beat)
    lstm, gru, tft  the sequence models (deep ensembles of `n_seeds` seeds, averaged)
Significance: Diebold-Mariano style t-statistic on per-month mean absolute-error differences (months are the independent-ish unit,
not the 100+ plants within a month, which move together).
"""
import time

import numpy as np
from sklearn.linear_model import Ridge

from . import models as M
from . import train as TR
from .models import QUANTILES
from .windows import Scaler

RIDGE_GRID = (0.1, 1.0, 10.0, 100.0, 1000.0)


def make_folds(target_t, n_folds=3, test_len=6, val_len=6):
    """Chronological folds over the target-month index. -> list of dict(train=(lo,hi), val=(lo,hi), test=(lo,hi)) half-open."""
    t = np.asarray(target_t)
    last = int(t.max()) + 1
    first = int(t.min())
    folds = []
    for k in range(n_folds):
        te_hi = last - (n_folds - 1 - k) * test_len
        te_lo = te_hi - test_len
        va_lo = te_lo - val_len
        if va_lo - first < 6:
            raise ValueError("not enough history for this many folds")
        folds.append({"train": (first, va_lo), "val": (va_lo, te_lo), "test": (te_lo, te_hi)})
    return folds


def _block(W, lo_hi):
    lo, hi = lo_hi
    return W.take((W.target_t >= lo) & (W.target_t < hi))


def _flat(sc, W):
    return np.hstack([sc.x(W.X).reshape(len(W), -1), sc.k(W.K)])


def fit_ridge(sc, tr, va):
    best = None
    for a in RIDGE_GRID:
        m = Ridge(alpha=a).fit(_flat(sc, tr), sc.y(tr.y).ravel())
        err = float(np.mean((m.predict(_flat(sc, va)) - sc.y(va.y).ravel()) ** 2))
        if best is None or err < best[0]:
            best = (err, a, m)
    return best[2], best[1]


def ridge_predict(model, sc, W):
    return sc.y_inv(model.predict(_flat(sc, W))).reshape(-1, 1)


def seasonal_naive_delta(W):
    return W.X[:, 0, 0].reshape(-1, 1)                     # y_rel at the oldest window month = y[s-11] - y[s]


def train_neural(kind, sc, tr, va, hidden, epochs, seed, lr=3e-3, batch=128, patience=6):
    model = M.build(kind, tr.X.shape[-1], tr.K.shape[-1], hidden=hidden, seed=seed)
    data = lambda W: (sc.x(W.X), sc.k(W.K), sc.y(W.y))                 # noqa: E731
    hist = TR.fit(model, data(tr), data(va), epochs=epochs, batch=batch, lr=lr, patience=patience, seed=seed)
    return model, hist


def neural_predict(model, sc, W):
    """-> (point delta (N,1), q10 delta, q90 delta or None, aux)."""
    out, aux = TR.predict(model, sc.x(W.X), sc.k(W.K))
    if out.shape[1] == 1:
        return sc.y_inv(out), None, None, aux
    mid = QUANTILES.index(0.5)
    return sc.y_inv(out[:, mid:mid + 1]), sc.y_inv(out[:, :1]), sc.y_inv(out[:, -1:]), aux


def metrics(delta_pred, W, lo=None, hi=None):
    e = delta_pred.reshape(-1) - W.y.reshape(-1)
    out = {"mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))), "n": int(len(e)),
           "bias": float(np.mean(e)), "mean_pct_error": float(100 * np.mean(np.abs(np.expm1(e))))}
    if lo is not None:
        inside = (W.y.reshape(-1) >= lo.reshape(-1)) & (W.y.reshape(-1) <= hi.reshape(-1))
        out["coverage"] = float(inside.mean())
        out["interval_width"] = float(np.mean(hi - lo))
    return out


def monthly_abs_errors(delta_pred, W):
    e = np.abs(delta_pred.reshape(-1) - W.y.reshape(-1))
    months = np.unique(W.target_t)
    return months, np.array([e[W.target_t == m].mean() for m in months])


def dm_test(err_a, err_b):
    """Diebold-Mariano style: mean of (err_a - err_b) over months / its standard error. Positive => model b is better."""
    d = np.asarray(err_a) - np.asarray(err_b)
    if len(d) < 3 or d.std(ddof=1) < 1e-12:                 # constant differences: no variance to test against (float noise is not variance)
        return {"mean_diff": float(d.mean()) if len(d) else float("nan"), "t": float("nan"), "months": int(len(d))}
    return {"mean_diff": float(d.mean()), "t": float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))), "months": int(len(d))}


def run_backtest(W, kinds=("lstm", "gru", "tft"), n_folds=3, test_len=6, val_len=6, hidden=12, epochs=30, n_seeds=2, patience=6,
                 progress=None):
    """-> dict with per-fold and pooled metrics, DM tests vs ridge, training histories and TFT interpretability."""
    folds = make_folds(W.target_t, n_folds, test_len, val_len)
    names = ["persistence", "seasonal_naive", "ridge"] + list(kinds)
    pooled_pred = {n: [] for n in names}
    pooled_lo, pooled_hi, tests = [], [], []
    fold_out, interp, started = [], {}, time.time()
    for fi, f in enumerate(folds):
        tr, va, te = _block(W, f["train"]), _block(W, f["val"]), _block(W, f["test"])
        if len(tr) < 50 or len(va) < 10 or len(te) < 10:
            raise ValueError("a fold has too few windows to train, validate or test")
        sc = Scaler().fit(tr.X, tr.K, tr.y)
        preds = {"persistence": np.zeros((len(te), 1)), "seasonal_naive": seasonal_naive_delta(te)}
        rm, alpha = fit_ridge(sc, tr, va)
        preds["ridge"] = ridge_predict(rm, sc, te)
        lo = hi = None
        row = {"fold": fi, "train_months": list(f["train"]), "val_months": list(f["val"]), "test_months": list(f["test"]),
               "n_train": len(tr), "n_val": len(va), "n_test": len(te), "ridge_alpha": alpha, "histories": {}}
        for kind in kinds:
            ps, qlo, qhi, hs = [], [], [], []
            for s in range(n_seeds):
                model, hist = train_neural(kind, sc, tr, va, hidden, epochs, seed=1000 * fi + s, patience=patience)
                p, a, b, aux = neural_predict(model, sc, te)
                ps.append(p)
                if a is not None:
                    qlo.append(a)
                    qhi.append(b)
                hs.append({"best_epoch": hist["best_epoch"], "stopped_epoch": hist["stopped_epoch"], "best_val": hist["best_val"],
                           "train_curve": hist["train"], "val_curve": hist["val"]})
                if kind == "tft" and s == 0 and fi == len(folds) - 1:
                    sel = np.concatenate([a_["selection"] for a_ in aux], axis=0).mean(axis=0)
                    att = np.concatenate([a_["attention"] for a_ in aux], axis=0).mean(axis=0)
                    interp = {"variable_selection": dict(zip(_names(), [float(x) for x in sel])), "attention_by_lag": [float(x) for x in att]}
                if progress:
                    progress(f"fold {fi + 1}/{len(folds)} {kind} seed {s + 1}/{n_seeds}", time.time() - started)
            preds[kind] = np.mean(ps, axis=0)
            if qlo:
                lo, hi = np.mean(qlo, axis=0), np.mean(qhi, axis=0)
            row["histories"][kind] = hs
            row[f"{kind}_seed_mae"] = [float(np.mean(np.abs(p.reshape(-1) - te.y.reshape(-1)))) for p in ps]
        row["metrics"] = {n: metrics(preds[n], te, lo if n == "tft" else None, hi if n == "tft" else None) for n in names}
        fold_out.append(row)
        for n in names:
            pooled_pred[n].append(preds[n])
        tests.append(te)
        if lo is not None:
            pooled_lo.append(lo)
            pooled_hi.append(hi)
    allte = _concat(tests)
    pooled_metrics, monthly = {}, {}
    for n in names:
        p = np.concatenate(pooled_pred[n], axis=0)
        has = n == "tft" and pooled_lo
        pooled_metrics[n] = metrics(p, allte, np.concatenate(pooled_lo) if has else None, np.concatenate(pooled_hi) if has else None)
        monthly[n] = monthly_abs_errors(p, allte)[1]
    base = pooled_metrics["persistence"]["mae"]
    for n in names:
        pooled_metrics[n]["skill_vs_persistence"] = 1 - pooled_metrics[n]["mae"] / base if base > 0 else float("nan")
    dm = {n: dm_test(monthly["ridge"], monthly[n]) for n in names if n != "ridge"}
    return {"folds": fold_out, "pooled": pooled_metrics, "dm_vs_ridge": dm, "interpretability": interp, "months": monthly_abs_errors(
        np.zeros((len(allte), 1)), allte)[0].tolist(), "monthly_mae": {n: monthly[n].tolist() for n in names},
        "config": {"kinds": list(kinds), "n_folds": n_folds, "test_len": test_len, "val_len": val_len, "hidden": hidden, "epochs": epochs,
                   "n_seeds": n_seeds}, "seconds": time.time() - started}


def _names():
    from .windows import STEP_FEATURES
    return STEP_FEATURES


def _concat(parts):
    from .windows import Windows
    return Windows(*[np.concatenate([getattr(p, a) for p in parts]) for a in ("X", "K", "y", "est_id", "target_t", "last_y", "target_period")])


def scaling_study(W, sizes=(20, 40, 80, 160), seed=0, hidden=12, epochs=30, kind="gru"):
    """Does the neural model catch up with the linear baseline as there is more data? Same last fold, growing plant counts.
    -> list of dict(plants, ridge_mae, neural_mae)."""
    plants = np.unique(W.est_id)
    rng = np.random.default_rng(seed)
    order = rng.permutation(plants)
    out = []
    for n in sizes:
        if n > len(plants):
            continue
        sub = W.take(np.isin(W.est_id, order[:n]))
        f = make_folds(sub.target_t, 1, 6, 6)[0]
        tr, va, te = _block(sub, f["train"]), _block(sub, f["val"]), _block(sub, f["test"])
        sc = Scaler().fit(tr.X, tr.K, tr.y)
        rm, _ = fit_ridge(sc, tr, va)
        r_mae = metrics(ridge_predict(rm, sc, te), te)["mae"]
        model, _ = train_neural(kind, sc, tr, va, hidden, epochs, seed=seed)
        n_mae = metrics(neural_predict(model, sc, te)[0], te)["mae"]
        out.append({"plants": int(n), "windows": int(len(tr)), "ridge_mae": r_mae, "neural_mae": n_mae, "kind": kind})
    return out
