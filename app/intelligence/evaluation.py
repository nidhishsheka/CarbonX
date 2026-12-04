"""Grades the monitoring system against the simulator's recorded truth. The ONLY intelligence module that reads Sim_* tables,
so nothing trained or deployed can see the answer."""
import pandas as pd

from ..dialect import query_df


def _query(sql, conn):
    return query_df(conn, sql)


def degradation_truth(conn):
    return _query("SELECT est_id, start_period, magnitude FROM Sim_Degradation", conn)


def evaluate_detection(scored, truth, panel_periods, horizon=8):
    """Plant-level detection quality.
    detected     a degrading plant counts as detected if it is flagged within `horizon` months of the drift starting
    false_alarm  a healthy plant counts as a false alarm if it is ever flagged
    Also: months-to-detection for the detected ones, and the plant-month false-flag rate on healthy plants."""
    idx = {p: i for i, p in enumerate(panel_periods)}
    start = {r.est_id: idx[r.start_period] for r in truth.itertuples()}
    flagged = scored[scored.flag]
    first_flag = flagged.groupby("est_id").t.min().to_dict()

    delays, detected = [], 0
    for est, s in start.items():
        f = flagged[(flagged.est_id == est) & (flagged.t >= s) & (flagged.t <= s + horizon)]
        if len(f):
            detected += 1
            delays.append(int(f.t.min() - s))
    healthy = scored[~scored.est_id.isin(start)]
    healthy_plants = healthy.est_id.nunique()
    ever = healthy[healthy.flag].est_id.nunique()
    return {"degraded_plants": len(start), "detected": detected, "recall": detected / len(start) if start else float("nan"),
            "median_delay_months": float(pd.Series(delays).median()) if delays else float("nan"),
            "healthy_plants": healthy_plants, "false_alarm_plants": ever,
            "false_alarm_rate": ever / healthy_plants if healthy_plants else float("nan"),
            "healthy_month_flag_rate": float(healthy.flag.mean()) if len(healthy) else float("nan")}
