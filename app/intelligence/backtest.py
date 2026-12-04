"""Chronological evaluation. Random k-fold would let a model train on next year to predict last year; these splits cannot.

  temporal_folds    expanding window: train on months < s, test on months [s, s + test_len). Same plants, future months.
                    This is the monitoring question: "is this plant doing what its conditions say it should, going forward?"
  cold_start_folds  hold out whole plants (all their months). This is the benchmarking question for a NEW establishment.
"""
import numpy as np
import pandas as pd


def temporal_folds(t, first_train_end=24, test_len=6):
    t = np.asarray(t)
    folds = []
    for start in range(first_train_end, int(t.max()) + 1, test_len):
        train, test = np.where(t < start)[0], np.where((t >= start) & (t < start + test_len))[0]
        if len(train) and len(test):
            folds.append({"name": f"months {start}-{min(start + test_len, int(t.max()) + 1) - 1}", "train": train, "test": test})
    return folds


def cold_start_folds(est_ids, k=5, seed=0):
    est_ids = np.asarray(est_ids)
    plants = np.unique(est_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(plants)
    folds = []
    for i, group in enumerate(np.array_split(plants, k)):
        test_mask = np.isin(est_ids, group)
        folds.append({"name": f"plants fold {i + 1}", "train": np.where(~test_mask)[0], "test": np.where(test_mask)[0]})
    return folds


def metrics(df, pred_log):
    """Errors judged on emissions themselves (kg), plus log-space fit. `bias` > 0 means the model over-predicts."""
    actual, pred = df["regulated_kg"].values, np.exp(pred_log)
    ape = np.abs(pred - actual) / actual
    err = pred_log - df["y"].values
    ss_res, ss_tot = float((err ** 2).sum()), float(((df["y"].values - df["y"].mean()) ** 2).sum())
    return {"n": len(df), "mdape": float(np.median(ape)), "mape": float(ape.mean()), "rmse_log": float(np.sqrt((err ** 2).mean())),
            "r2_log": 1 - ss_res / ss_tot if ss_tot > 0 else float("nan"), "bias": float(err.mean())}


def run_backtest(panel, models, folds):
    """Fit each model on each fold's training rows, predict the test rows. Returns (results, out-of-fold predictions)."""
    rows, oof = [], {name: pd.Series(np.nan, index=panel.index) for name in models}
    for fold in folds:
        train, test = panel.iloc[fold["train"]], panel.iloc[fold["test"]]
        for name, make in models.items():
            m = make() if callable(make) else make
            pred = m.fit(train).predict(test)
            oof[name].iloc[fold["test"]] = pred
            rows.append({"model": name, "fold": fold["name"], **metrics(test, pred)})
    return pd.DataFrame(rows), pd.DataFrame(oof)


def leaderboard(results):
    """Average over folds, weighted by fold size, best (lowest median error) first."""
    def agg(g):
        w = g["n"] / g["n"].sum()
        return pd.Series({c: float((g[c] * w).sum()) for c in ("mdape", "mape", "rmse_log", "r2_log", "bias")} | {"folds": len(g)})
    return results.groupby("model").apply(agg, include_groups=False).sort_values("mdape")
