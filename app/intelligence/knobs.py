"""The vocabulary of explanation: which columns move together, and which levers a plant can pull.

A model reads a plant-month through many columns, several of which are the SAME fact in different clothes
(`log_production`, `production_t` and `utilization` are one decision). Every explainer here edits the table through
this module, so a "what if" can never produce an impossible row (utilisation 0.9 with a production that implies 0.5).

GROUPS    columns that must move together, labelled for people. Shapley values are computed over these groups: with 9
          of them every coalition can be enumerated exactly (2^9 = 512), so attributions are exact, not sampled.
KNOBS     single levers with bounds and consistent derived columns, shared by partial dependence, counterfactuals and
          (in Phase 4) the digital twin's scenario sliders.
"""
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import dataset as D

GROUPS = {
    "load": ("Production & load", ["log_production", "production_t", "utilization", "planned_utilization", "log_capacity", "capacity_t"]),
    "operations": ("Operating hours & maintenance", ["operating_hours", "operating_hours_raw", "maintenance_flag"]),
    "weather": ("Temperature", ["avg_temp_c"]),
    "season": ("Season", ["month_sin", "month_cos"]),
    "energy_mix": ("Renewable electricity share", ["renewable_share"]),
    "age": ("Plant age", ["age_years"]),
    "practices": ("Automation & management", ["automation", "mgmt_score"]),
    "grid": ("Grid carbon factor", ["grid_factor"]),
    "sector_fuel": ("Sector & fuel", ["sector", "fuel_type"] + [f"sector_{k}" for k in D.SECTOR_KEYS] + [f"fuel_{k}" for k in D.FUEL_KEYS]),
}
GROUP_LABELS = {k: v[0] for k, v in GROUPS.items()}
GROUP_COLUMNS = {k: list(v[1]) for k, v in GROUPS.items()}

# columns the models and the physics prior read beyond the feature list (the prior works from raw values)
RAW_READ = ["production_t", "operating_hours_raw", "capacity_t", "sector", "fuel_type"]


def grouped_columns():
    return {c for cols in GROUP_COLUMNS.values() for c in cols}


@dataclass(frozen=True)
class Knob:
    name: str
    label: str
    unit: str
    lo: float
    hi: float
    actionable: bool                      # can a plant manager actually change it?
    apply: Callable                       # (df, value) -> new df with every dependent column kept consistent
    group: str                            # the Shapley group this knob lives in
    columns: tuple                        # every column apply() writes; the first is the lever's own value


def _set(*cols, clip=None):
    def apply(df, value):
        out = df.copy()
        v = float(np.clip(value, *clip)) if clip else float(value)
        for c in cols:
            out[c] = v
        return out
    return apply


def _set_utilization(df, value):
    out = df.copy()
    u = float(max(value, 0.0))
    out["utilization"] = u
    out["production_t"] = u * out["capacity_t"].values
    out["log_production"] = np.log1p(out["production_t"].values)
    return out


KNOBS = {
    "renewable_share": Knob("renewable_share", "Renewable electricity share", "fraction", 0.0, 1.0, True, _set("renewable_share", clip=(0, 1)), "energy_mix", ("renewable_share",)),
    "mgmt_score": Knob("mgmt_score", "Management score", "0-1", 0.0, 1.0, True, _set("mgmt_score", clip=(0, 1)), "practices", ("mgmt_score",)),
    "automation": Knob("automation", "Automation level", "0-1", 0.0, 1.0, True, _set("automation", clip=(0, 1)), "practices", ("automation",)),
    "operating_hours": Knob("operating_hours", "Operating hours per month", "hours", 0.0, 744.0, True, _set("operating_hours", "operating_hours_raw", clip=(0, 744)), "operations", ("operating_hours", "operating_hours_raw")),
    "utilization": Knob("utilization", "Capacity utilisation", "fraction", 0.05, 1.2, False, _set_utilization, "load", ("utilization", "production_t", "log_production")),
    "avg_temp_c": Knob("avg_temp_c", "Average temperature", "deg C", -5.0, 45.0, False, _set("avg_temp_c"), "weather", ("avg_temp_c",)),
    "age_years": Knob("age_years", "Plant age", "years", 0.0, 60.0, False, _set("age_years", clip=(0, 60)), "age", ("age_years",)),
}


def current_value(row, name):
    """The knob's present value in a one-row frame."""
    return float(row[KNOBS[name].columns[0]].iloc[0])


def log_delta_to_pct(d):
    """A change of d in log-emissions as a percentage change."""
    return (math.exp(d) - 1.0) * 100.0
