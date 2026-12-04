"""Feature engineering for the price model.

ONE function builds features for every row, including the newest one. Training uses the rows
whose next-day target is known; prediction uses the last row. Because both come from the same
call, a model can never be trained on one definition and queried with another.

Every feature at row t is computed from rows <= t only (no look-ahead).
"""
import numpy as np
import pandas as pd

PRICE_FEATURES = [
    "ret1",          # price change vs previous trading day
    "ret2",          # the change before that
    "dev_ma3",       # distance of price from its 3-day mean (short-term mean reversion)
    "dev_ma10",      # distance of price from its 10-day mean (longer-term mean reversion)
    "log_volume",    # credits traded that day
    "active_listings",
    "log_supply",    # credits listed for sale at close
    "gap_days",      # calendar days since the previous trading day (history is irregular)
]
WARMUP_DAYS = 4      # the first row with every feature is index 4 (dev_ma10 needs 5 observations)

REQUIRED_COLUMNS = ["trade_date", "avg_price", "credits_traded", "active_listings", "credits_available"]


def _safe_ratio(num, den):
    out = num / den
    return out.replace([np.inf, -np.inf], np.nan)


def build_price_frame(history):
    """history: DataFrame with REQUIRED_COLUMNS (one row per trading day).

    Returns a frame sorted by date with columns:
        trade_date, price, <PRICE_FEATURES>, target_price, target_ret, ready
    `ready` = all features present (the model can be queried for this row).
    `target_*` is NaN on the newest row: that row is for PREDICTING, not training.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in history.columns]
    if missing:
        raise ValueError(f"history is missing columns: {missing}")

    h = history.sort_values("trade_date").reset_index(drop=True)
    dates = pd.to_datetime(h["trade_date"])
    p = h["avg_price"].astype(float).where(h["avg_price"] > 0)      # a 0/neg price can't be a divisor

    f = pd.DataFrame({"trade_date": h["trade_date"].astype(str), "price": p})
    f["ret1"] = _safe_ratio(p, p.shift(1)) - 1
    f["ret2"] = _safe_ratio(p.shift(1), p.shift(2)) - 1
    f["dev_ma3"] = _safe_ratio(p, p.rolling(3).mean()) - 1
    f["dev_ma10"] = _safe_ratio(p, p.rolling(10, min_periods=5).mean()) - 1
    f["log_volume"] = np.log1p(h["credits_traded"].astype(float).clip(lower=0))
    f["active_listings"] = h["active_listings"].astype(float)
    f["log_supply"] = np.log1p(h["credits_available"].astype(float).clip(lower=0))
    f["gap_days"] = dates.diff().dt.days.astype(float)

    f["target_price"] = p.shift(-1)
    f["target_ret"] = _safe_ratio(f["target_price"], p) - 1
    f["ready"] = f[PRICE_FEATURES].notna().all(axis=1) & p.notna()
    return f
