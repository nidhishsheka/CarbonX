"""Next-trading-day price forecast, with an honest validation story.

  * Features come from ONE builder (features.py) used for training and for the live query.
  * The model predicts the next-day *return* (scale-free), with a regularised linear model.
  * Quality is measured by walk-forward backtest: at each past day, fit only on earlier days,
    forecast the following day, compare with what really happened.
  * The model must beat the naive forecast "tomorrow = today" by MIN_SKILL, otherwise the naive
    forecast is what gets reported (and the response says so).
  * Too little history -> no forecast at all (never fits a model to a handful of points).
"""
import os

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import load_market_history
from .features import PRICE_FEATURES, WARMUP_DAYS, build_price_frame

DB_NAME = os.environ.get("CARBONX_DB", os.path.join(os.path.dirname(__file__), "..", "..", "cc.db"))

MIN_TRAIN = 7            # training rows before the first backtest forecast
MIN_BACKTEST = 5         # backtest forecasts needed to judge the model
MIN_USABLE = MIN_TRAIN + MIN_BACKTEST
MIN_DAYS = MIN_USABLE + WARMUP_DAYS + 1   # warm-up days + the newest day (its target is unknown)
MIN_SKILL = 0.05         # model MAE must be >= 5% lower than naive MAE
BACKTEST_MAX = 60        # only the most recent forecasts are scored
INTERVAL_Q = 0.8         # empirical prediction interval from backtest errors
RIDGE_ALPHA = 3.0


def _new_model():
    return make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))


def _predict_return(model, x_row, y_train):
    r = float(model.predict(x_row)[0])
    return float(np.clip(r, y_train.min(), y_train.max()))   # never extrapolate beyond observed moves


def forecast_price(history):
    """history: DataFrame from data.load_market_history. Returns a JSON-friendly dict."""
    frame = build_price_frame(history)
    n_days = len(frame)
    usable = frame[frame["ready"] & frame["target_ret"].notna()].reset_index(drop=True)

    if n_days == 0 or len(usable) < MIN_USABLE or not bool(frame.iloc[-1]["ready"]):
        return {
            "available": False, "n_days": n_days, "usable_rows": len(usable),
            "message": (f"Need at least {MIN_DAYS} trading days of history to validate a price "
                        f"forecast; have {n_days}."),
        }

    X = usable[PRICE_FEATURES].to_numpy()
    y = usable["target_ret"].to_numpy()
    price = usable["price"].to_numpy()
    actual_next = usable["target_price"].to_numpy()

    # ---- walk-forward backtest (each fit sees only earlier rows)
    start = max(MIN_TRAIN, len(usable) - BACKTEST_MAX)
    err_model, err_naive = [], []
    for i in range(start, len(usable)):
        m = _new_model().fit(X[:i], y[:i])
        guess = price[i] * (1 + _predict_return(m, X[i:i + 1], y[:i]))
        err_model.append(abs(guess - actual_next[i]))
        err_naive.append(abs(price[i] - actual_next[i]))
    mae_model, mae_naive = float(np.mean(err_model)), float(np.mean(err_naive))
    skill = 1 - mae_model / mae_naive if mae_naive > 0 else 0.0
    use_model = skill >= MIN_SKILL

    # ---- the live forecast: newest row (features known, target unknown)
    latest = frame.iloc[-1]
    current = float(latest["price"])
    if use_model:
        model = _new_model().fit(X, y)
        x_latest = latest[PRICE_FEATURES].to_numpy(dtype=float).reshape(1, -1)
        predicted = current * (1 + _predict_return(model, x_latest, y))
        errors, mae = err_model, mae_model
        message = None
    else:
        predicted, errors, mae = current, err_naive, mae_naive
        message = ("The model did not beat the naive last-price forecast on recent history, "
                   "so the last price is shown.")

    q = float(np.quantile(errors, INTERVAL_Q))
    return {
        "available": True,
        "method": "ridge" if use_model else "naive",
        "as_of": str(latest["trade_date"]),
        "horizon": "next trading day",
        "current_price": round(current, 2),
        "predicted_price": round(float(predicted), 2),
        "interval_low": round(max(0.0, predicted - q), 2),
        "interval_high": round(predicted + q, 2),
        "interval_coverage": INTERVAL_Q,
        "mae": round(mae, 2),
        "baseline_mae": round(mae_naive, 2),
        "skill": round(skill, 3),
        "n_days": n_days,
        "backtest_points": len(err_model),
        "message": message,
    }


def get_price_prediction(db_path=None):
    """Convenience wrapper used by the web pages."""
    from ..db import connect
    conn = connect(db_path or DB_NAME)
    try:
        history = load_market_history(conn)
    finally:
        conn.close()
    return forecast_price(history)


if __name__ == "__main__":
    print(get_price_prediction())
