"""Grading causal estimators against the simulator's planted truth. The ONLY causal module allowed to read Sim_* tables.

In real data nobody knows the true effect. Here the simulator stores each plant-month's factual and counterfactual emissions,
so the true effect on regulated emissions is known exactly and every estimator can be graded: bias, error, interval coverage,
and whether it survives the two failure modes the simulator can switch on (hidden confounding and pre-trend violation).
"""
import numpy as np

from . import data as CD


def true_effects(conn, study, df):
    """Per-plant true log effect on regulated intensity over the outcome window, for adopters in `df`.
    Counterfactual regulated = factual regulated - true effect (adoption changes only scope 2, which is regulated)."""
    T = study.T
    first = study.periods[T - CD.POST_MONTHS]
    out = {}
    for est in df.index[df.t == 1]:
        row = conn.execute(
            "SELECT SUM(true_effect_kg) AS eff FROM Sim_Truth WHERE est_id = ? AND period >= ?", (int(est), first)).fetchone()
        reg_f = float(df.loc[est, "regulated_kg_last12"])
        reg_c = reg_f - float(row["eff"])
        out[int(est)] = float(np.log(reg_f / reg_c))
    return out


def true_att(conn, study, df):
    te = true_effects(conn, study, df)
    return float(np.mean(list(te.values()))), te


def propensity_truth(conn):
    """est_id -> (true propensity, latent skill)."""
    return {r["est_id"]: (r["propensity"], r["latent_skill"]) for r in conn.execute("SELECT est_id, propensity, latent_skill FROM Sim_Plant_Truth")}
