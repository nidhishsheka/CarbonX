"""Observable data for causal analysis: who adopted renewable electricity, when, and what happened to their emissions intensity.

Reads ONLY observable tables (Ops_Period, Plant_Profile, Ops_Event). It never touches the Sim_* ground truth; that lives in
evaluation.py and nowhere else (a test enforces this).

Two shapes of the same data, because different identification strategies need different ones:

  CrossSection  one row per plant. Covariates are measured in the plant's FIRST 12 months, which precede every adoption
                (adopters need >= 12 clean months before and after), so they cannot be consequences of the treatment.
                Outcome: log regulated emissions intensity (kg per tonne) over the LAST 12 months, when every adopter has
                completed its ramp-up. Used by regression, matching, IPW, AIPW and the effect-heterogeneity model.
  Panel         plant x month matrix of log intensity with each plant's adoption month. Used by difference-in-differences.

The outcome is intensity (kg per tonne) rather than total emissions so that a plant's growth in output is not mistaken for
an effect of the treatment.
"""
import math

import numpy as np
import pandas as pd

from ..intelligence import dataset as D

PRE_MONTHS = 12
POST_MONTHS = 12
RAMP_MONTHS = 3
EVENT_TYPE = "renewable_ppa"

STRUCTURAL = ["log_capacity", "age_years", "automation", "mgmt_score", "grid_factor", "base_util", "base_elec_share"]


class CausalDataError(ValueError):
    pass


def adoption_events(conn):
    """est_id -> period of the first recorded adoption event."""
    out = {}
    for r in conn.execute("SELECT est_id, MIN(period) AS period FROM Ops_Event WHERE event_type = ? GROUP BY est_id", (EVENT_TYPE,)):
        out[r["est_id"]] = r["period"]
    return out


class Study:
    """Everything an estimator needs, derived once from the observable tables."""

    def __init__(self, conn, est_ids=None):
        pan = D.build_panel(conn, est_ids)
        if pan.empty:
            raise CausalDataError("There are no plant-month records to analyse.")
        pan = pan[(pan.production_t > 0)].copy()
        pan["li"] = np.log(pan.regulated_kg / pan.production_t)          # log regulated intensity
        self.periods = sorted(pan.period.unique())
        self.T = len(self.periods)
        if self.T < PRE_MONTHS + POST_MONTHS + RAMP_MONTHS:
            raise CausalDataError(f"Need at least {PRE_MONTHS + POST_MONTHS + RAMP_MONTHS} months of history; found {self.T}.")
        counts = pan.groupby("est_id").size()
        full = counts[counts == self.T].index
        self.dropped_incomplete = int(len(counts) - len(full))
        pan = pan[pan.est_id.isin(full)]
        self.pan = pan.sort_values(["est_id", "t"]).reset_index(drop=True)
        events = adoption_events(conn)
        index = {p: i for i, p in enumerate(self.periods)}
        self.ids = sorted(full)
        g = []
        for e in self.ids:
            g.append(index[events[e]] if e in events and events[e] in index else -1)
        self.g = np.array(g)
        self.sector = pan.groupby("est_id").sector.first().reindex(self.ids).to_numpy()
        self._eligible()

    # ---------------------------------------------------------------- eligibility
    def _eligible(self):
        """Adopters whose adoption is too early (no clean pre-period) or too late (ramp not finished by the outcome window)
        cannot be analysed by these designs; they are excluded and counted, never silently kept."""
        T = self.T
        bad_early = (self.g >= 0) & (self.g < PRE_MONTHS)
        bad_late = (self.g >= 0) & (self.g + RAMP_MONTHS - 1 > T - POST_MONTHS)      # ramp must finish before the outcome window opens
        self.keep = ~(bad_early | bad_late)
        self.excluded = {"adopted_before_a_clean_pre_period": int(bad_early.sum()), "adopted_too_late_to_finish_ramp": int(bad_late.sum())}

    # ----------------------------------------------------------------- panel matrix
    def panel(self):
        """(Y, g, ids, sector): deseasonalised log-intensity matrix (plants x months), adoption month index or -1."""
        pan = self.pan
        Y = pan.pivot(index="est_id", columns="t", values="li").reindex(self.ids).to_numpy()
        month = np.array([int(p[5:7]) for p in self.periods])
        sectors = self.sector
        ctrl = (self.g < 0)
        out = Y.copy()
        for s in np.unique(sectors):
            for m in range(1, 13):
                cols = month == m
                rows = (sectors == s) & ctrl
                if rows.sum() == 0:
                    continue
                mu = Y[np.ix_(rows, cols)].mean()
                out[np.ix_(sectors == s, cols)] -= mu                           # remove sector x calendar-month level
        k = self.keep
        return out[k], self.g[k], [e for e, kk in zip(self.ids, k) if kk], sectors[k]

    # ----------------------------------------------------------------- cross-section
    def cross_section(self):
        """-> DataFrame, one row per eligible plant: covariates (first 12 months), `t` (adopter), outcome `y`, `pre_outcome`."""
        pan = self.pan
        first = pan[pan.t < PRE_MONTHS]
        last = pan[pan.t >= self.T - POST_MONTHS]
        f = first.groupby("est_id")
        l = last.groupby("est_id")
        df = pd.DataFrame(index=self.ids)
        df["g"] = self.g
        df["sector"] = self.sector
        for c in ["log_capacity", "automation", "mgmt_score", "grid_factor"]:
            df[c] = f[c].first().reindex(self.ids)
        df["age_years"] = f["age_years"].first().reindex(self.ids)
        df["base_util"] = f["utilization"].mean().reindex(self.ids)
        df["base_elec_share"] = (f["electricity_kg"].sum() / f["regulated_kg"].sum()).reindex(self.ids)
        df["pre_outcome"] = np.log(f["regulated_kg"].sum() / f["production_t"].sum()).reindex(self.ids)
        df["y"] = np.log(l["regulated_kg"].sum() / l["production_t"].sum()).reindex(self.ids)
        df["regulated_kg_last12"] = l["regulated_kg"].sum().reindex(self.ids)
        df["t"] = (df.g >= 0).astype(int)
        for s in sorted(set(self.sector)):
            df[f"sector_{s}"] = (df.sector == s).astype(int)
        df = df[self.keep]
        df.index.name = "est_id"
        if df.t.sum() < 5 or (1 - df.t).sum() < 5:
            raise CausalDataError(f"Need at least 5 adopters and 5 non-adopters; found {int(df.t.sum())} and {int((1 - df.t).sum())}.")
        return df


def covariate_names(df, proxy=False):
    """Structural covariates plus sector dummies (one dropped); `proxy=True` adds the pre-period outcome."""
    sec = sorted(c for c in df.columns if c.startswith("sector_"))[1:]
    cols = [c for c in STRUCTURAL if c in df.columns] + sec
    if proxy:
        cols.append("pre_outcome")
    return cols


def design(df, cols):
    """Standardised covariate matrix (columns with no variance are dropped)."""
    X = df[cols].to_numpy(dtype=float)
    sd = X.std(axis=0)
    keep = sd > 1e-12
    X = (X[:, keep] - X[:, keep].mean(axis=0)) / sd[keep]
    return X, [c for c, k in zip(cols, keep) if k]


def pct(effect_log):
    """A log-intensity effect as a percentage change in emissions intensity."""
    return 100.0 * (math.exp(effect_log) - 1.0)
