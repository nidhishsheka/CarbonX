"""Explainable AI for the Carbon Intelligence Engine.

Everything here treats a model as a black box with `predict(df) -> log kg` and edits the plant-month table only through
`knobs`, so the same code explains a linear model, a boosted hybrid, or the stacked ensemble.

  shapley_groups        EXACT Shapley values over the 9 feature groups (all 512 coalitions are enumerated, none sampled).
                        Interventional: "absent" groups take their value from a background of reference plant-months.
                        Efficiency holds to machine precision:  sum(phi) = f(x) - mean f(background).
  explain_change        "Why did emissions change between month A and month B?"  Shapley with A as the baseline, so the
                        model's own change splits exactly across the groups. The remainder (actual change minus what the
                        model attributes to conditions) is reported as UNEXPLAINED, never hidden. In kg, via the log-mean
                        (LMDI) split, so the parts add up to the real kg difference.
  permutation_importance  how much held-out accuracy a group is responsible for (shuffled jointly, repeated).
  partial_dependence    average (and per-plant ICE) response of emissions to one lever.
  counterfactuals       the cheapest changes to ACTIONABLE levers that reach a target reduction, within bounds.
  reliability           how far to trust one explanation: out-of-distribution, model disagreement, attribution stability.

What these are NOT: attributions describe the MODEL. They are causal only to the extent the model captured the physics;
counterfactuals inherit that limit. Phase 5 (causal inference) tests the causal claims against ground truth.
"""
import itertools
import math

import numpy as np
import pandas as pd

from . import knobs as K

GROUP_ORDER = list(K.GROUPS)


# ------------------------------------------------------------------------------------------------ exact Shapley
def _subset_masks(n):
    """All 2^n coalitions as a boolean matrix, row i = bits of i."""
    idx = np.arange(2 ** n)
    return ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(bool)


def _shapley_weights(n):
    """w[s] = s!(n-s-1)!/n!, the weight of a coalition of size s that a player joins."""
    return np.array([math.factorial(s) * math.factorial(n - s - 1) / math.factorial(n) for s in range(n)])


def _composite(background, x, masks, groups):
    """For every coalition and every background row: the background row with the coalition's groups set from x."""
    k = len(background)
    bg = pd.concat([background] * len(masks), ignore_index=True)               # coalition-major: [coalition0 x k rows, coalition1 x k rows, ...]
    sel_all = np.repeat(masks, k, axis=0)
    for g_i, g in enumerate(groups):
        sel = sel_all[:, g_i]
        for col in K.GROUP_COLUMNS[g]:
            if col in bg.columns:
                bg[col] = np.where(sel, x[col].iloc[0], bg[col].values)
    return bg


def shapley_groups(model, x, background, groups=None):
    """phi[group] in log-emissions, plus the base value E[f(background)] and f(x).  `x` is a one-row frame."""
    groups = list(groups or GROUP_ORDER)
    n = len(groups)
    masks = _subset_masks(n)
    comp = _composite(background, x, masks, groups)
    pred = np.asarray(model.predict(comp), dtype=float).reshape(len(masks), len(background)).mean(axis=1)   # v(S)
    sizes = masks.sum(axis=1)
    w = _shapley_weights(n)
    phi = np.zeros(n)
    for g in range(n):
        with_g = np.where(masks[:, g])[0]
        without = with_g ^ (1 << g)                                                  # same coalition minus g (bit g cleared)
        phi[g] = float(np.sum(w[sizes[without]] * (pred[with_g] - pred[without])))
    return {"phi": dict(zip(groups, phi)), "base": float(pred[0]), "fx": float(pred[-1]), "groups": groups}


def local_explanation(model, x, background, groups=None):
    """Why this plant-month is predicted where it is, relative to the typical background plant-month."""
    r = shapley_groups(model, x, background, groups)
    rows = [{"group": g, "label": K.GROUP_LABELS[g], "log_effect": v, "pct_effect": K.log_delta_to_pct(v)} for g, v in r["phi"].items()]
    rows.sort(key=lambda d: -abs(d["log_effect"]))
    return {"base_log": r["base"], "prediction_log": r["fx"], "contributions": rows,
            "residual_check": r["fx"] - r["base"] - sum(r["phi"].values())}


def global_shap_importance(model, df, background, n=40, seed=0, groups=None):
    """Mean |phi| per group over a random sample of plant-months."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(df), size=min(n, len(df)), replace=False)
    acc = {g: [] for g in (groups or GROUP_ORDER)}
    for i in pick:
        r = shapley_groups(model, df.iloc[[i]], background, groups)
        for g, v in r["phi"].items():
            acc[g].append(abs(v))
    out = [{"group": g, "label": K.GROUP_LABELS[g], "mean_abs_log_effect": float(np.mean(v))} for g, v in acc.items()]
    return sorted(out, key=lambda d: -d["mean_abs_log_effect"])


# --------------------------------------------------------------------------------------- why did emissions change?
def _log_mean(a, b):
    """The logarithmic mean of two positive numbers: (b - a) / ln(b / a); a when they are equal."""
    if a <= 0 or b <= 0:
        raise ValueError("log-mean needs positive values")
    return a if abs(b - a) < 1e-12 * max(a, b) else (b - a) / math.log(b / a)


def explain_change(model, row_a, row_b, groups=None):
    """Decompose the change in regulated emissions from plant-month A to B.

    Each group's share of the MODEL'S change is its exact Shapley value with A as the baseline. Whatever the model's
    change does not account for is `unexplained`: a real change in how the plant behaves that no operating condition
    explains. It is the part to investigate, so it gets its own line. kg figures use the log-mean split and sum EXACTLY
    to the observed kg difference."""
    groups = list(groups or GROUP_ORDER)
    r = shapley_groups(model, row_b, row_a, groups)                                   # baseline = A (one row), target = B
    model_delta = r["fx"] - r["base"]
    ya, yb = float(row_a["y"].iloc[0]), float(row_b["y"].iloc[0])
    actual_delta = yb - ya
    unexplained = actual_delta - model_delta
    kga, kgb = math.exp(ya), math.exp(yb)
    scale = _log_mean(kga, kgb)                                                        # kg per unit of log change
    parts = [{"key": g, "label": K.GROUP_LABELS[g], "log": v, "kg": scale * v} for g, v in r["phi"].items()]
    parts.append({"key": "unexplained", "label": "Not explained by operating conditions", "log": unexplained, "kg": scale * unexplained})
    parts.sort(key=lambda d: -abs(d["kg"]))
    return {"from_kg": kga, "to_kg": kgb, "delta_kg": kgb - kga, "pct_change": (kgb / kga - 1) * 100.0,
            "model_delta_log": model_delta, "actual_delta_log": actual_delta, "parts": parts,
            "sum_kg": sum(p["kg"] for p in parts)}


# ----------------------------------------------------------------------------------------- permutation importance
def permutation_importance(model, df, repeats=5, seed=0, groups=None):
    """Increase in mean absolute error (log kg) when one group's columns are shuffled TOGETHER across plant-months.
    Shuffling a group as a unit keeps its columns consistent with each other; shuffling the single columns of a group
    would create impossible rows. Evaluate on HELD-OUT data: on training data it measures memorisation."""
    rng = np.random.default_rng(seed)
    y = df["y"].values
    base = float(np.mean(np.abs(np.asarray(model.predict(df)) - y)))
    out = []
    for g in (groups or GROUP_ORDER):
        cols = [c for c in K.GROUP_COLUMNS[g] if c in df.columns]
        deltas = []
        for _ in range(repeats):
            perm = rng.permutation(len(df))
            shuffled = df.copy()
            shuffled[cols] = df[cols].values[perm]
            deltas.append(float(np.mean(np.abs(np.asarray(model.predict(shuffled)) - y))) - base)
        out.append({"group": g, "label": K.GROUP_LABELS[g], "mae_increase": float(np.mean(deltas)), "sd": float(np.std(deltas))})
    out.sort(key=lambda d: -d["mae_increase"])
    return {"baseline_mae": base, "groups": out}


# ----------------------------------------------------------------------------------------------- partial dependence
def partial_dependence(model, df, knob, grid=None, n_grid=15, ice_rows=0, seed=0):
    """Average predicted log-emissions as one lever is set to each grid value for every row (ICE = the per-row curves).
    The lever edits keep derived columns consistent (setting utilisation also sets production)."""
    kb = K.KNOBS[knob]
    if grid is None:
        lo, hi = np.nanpercentile(df[kb.columns[0]], [2, 98])
        grid = np.linspace(max(lo, kb.lo), min(hi, kb.hi), n_grid)
    grid = np.asarray(grid, dtype=float)
    curves = np.vstack([np.asarray(model.predict(kb.apply(df, v)), dtype=float) for v in grid])      # grid x rows
    out = {"knob": knob, "label": kb.label, "unit": kb.unit, "grid": grid.tolist(), "mean_log": curves.mean(axis=1).tolist(),
           "pct_vs_first": [K.log_delta_to_pct(v - curves.mean(axis=1)[0]) for v in curves.mean(axis=1)]}
    if ice_rows:
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(df), size=min(ice_rows, len(df)), replace=False)
        out["ice"] = curves[:, pick].T.tolist()
    return out


# -------------------------------------------------------------------------------------------------- counterfactuals
# Illustrative effort weights: what it takes to move each lever its full range. They are ASSUMPTIONS for ranking options,
# not measured costs, and the page says so. Only their ratios matter.
DEFAULT_EFFORT = {"renewable_share": 1.0, "mgmt_score": 0.8, "automation": 1.5, "operating_hours": 0.6}
# how far a lever may realistically move: (direction, fraction of its remaining headroom allowed)
# in a two-lever option each lever must use at least this share of its allowed move, or it is a single-lever option with a nudge
MIN_SHARE_OF_MOVE = 0.2
DEFAULT_MAX_MOVE = {"renewable_share": 1.0, "mgmt_score": 0.6, "automation": 0.6, "operating_hours": 0.25}


def _bounds(row, name, max_move):
    kb = K.KNOBS[name]
    cur = K.current_value(row, name)
    if name == "operating_hours":
        return cur, max(0.0, cur * (1 - max_move[name]))                               # cutting idle hours is the only direction
    return cur, cur + (kb.hi - cur) * max_move[name]                                    # raising towards the best value


def counterfactuals(model, row, target_pct=-10.0, levers=None, effort=None, max_move=None, top=5, steps=21):
    """The cheapest combinations (one or two levers) of ACTIONABLE changes that bring predicted emissions down by
    at least |target_pct| percent for the same production. Cost = sum of (fraction of the allowed move used) x effort.
    Exhaustive on a grid, not a heuristic: every option listed was evaluated by the model. Honest about failure:
    if no combination reaches the target it returns the best achievable reduction instead."""
    effort = {**DEFAULT_EFFORT, **(effort or {})}
    max_move = {**DEFAULT_MAX_MOVE, **(max_move or {})}
    names = [n for n in (levers or [k for k, v in K.KNOBS.items() if v.actionable])]
    base = float(model.predict(row)[0])
    want = math.log(1 + target_pct / 100.0)                                             # target change in log
    fracs = np.linspace(0, 1, steps)

    def apply(name, f):
        cur, end = _bounds(row, name, max_move)
        return cur + (end - cur) * f

    options = []
    for r in (1, 2):
        for combo in itertools.combinations(names, r):
            cur_df = pd.concat([row] * (steps ** r), ignore_index=True)
            fs = np.array(list(itertools.product(fracs, repeat=r)))
            for j, name in enumerate(combo):
                cur, end = _bounds(row, name, max_move)
                kb = K.KNOBS[name]
                vals = cur + (end - cur) * fs[:, j]
                cur_df = _apply_vector(cur_df, kb, vals)
            pred = np.asarray(model.predict(cur_df), dtype=float) - base
            cost = (fs * np.array([effort[n] for n in combo])[None, :]).sum(axis=1)
            uses_all = (fs >= (MIN_SHARE_OF_MOVE if r == 2 else 1e-9)).all(axis=1)     # a 2-lever option must use both levers meaningfully
            ok = np.where((pred <= want + 1e-12) & uses_all)[0]
            if len(ok):
                best = ok[np.argmin(cost[ok])]
                options.append(_option(row, combo, fs[best], pred[best], cost[best], max_move))
            elif r == 1:
                pool = np.where(uses_all)[0]
                best = pool[np.argmin(pred[pool])]
                options.append(_option(row, combo, fs[best], pred[best], cost[best], max_move, reached=False))
    reached = sorted((o for o in options if o["reached"]), key=lambda o: o["cost"])
    if reached:
        return {"target_pct": target_pct, "reached": True, "options": _dedupe(reached)[:top]}
    best = sorted(options, key=lambda o: o["predicted_pct"])[:top]
    return {"target_pct": target_pct, "reached": False, "options": best}


def _apply_vector(df, kb, values):
    """Apply a different lever value to each row (a knob's apply takes one scalar, so rows are grouped by value)."""
    out = df.copy()
    for v in np.unique(values):
        m = values == v
        out.loc[m, list(kb.columns)] = kb.apply(df[m], float(v))[list(kb.columns)].values
    return out


def _option(row, combo, fracs, pred_log, cost, max_move, reached=True):
    changes = []
    for name, f in zip(combo, fracs):
        if f <= 0:
            continue
        cur, end = _bounds(row, name, max_move)
        new = cur + (end - cur) * f
        changes.append({"lever": name, "label": K.KNOBS[name].label, "unit": K.KNOBS[name].unit, "from": cur, "to": float(new)})
    return {"changes": changes, "predicted_pct": K.log_delta_to_pct(pred_log), "cost": float(cost), "reached": bool(reached)}


def _dedupe(options):
    seen, out = set(), []
    for o in options:
        key = tuple(c["lever"] for c in o["changes"])
        if key not in seen:
            seen.add(key)
            out.append(o)
    return out


# ------------------------------------------------------------------------------------------------------ reliability
def _spearman(a, b):
    ra, rb = pd.Series(a).rank().values, pd.Series(b).rank().values
    if np.std(ra) == 0 or np.std(rb) == 0:
        return 1.0 if np.allclose(ra, rb) else 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def distribution_check(train, row, columns=("utilization", "avg_temp_c", "age_years", "renewable_share", "mgmt_score", "automation", "operating_hours"), lo=1, hi=99):
    """Which of this row's inputs fall outside the central 98% of what the model was trained on."""
    outside = []
    for c in columns:
        v = float(row[c].iloc[0])
        if np.isnan(v):
            continue
        a, b = np.nanpercentile(train[c], [lo, hi])
        if v < a or v > b:
            outside.append({"column": c, "value": v, "train_range": [float(a), float(b)]})
    return outside


def reliability(models, train, row, background, interval=None, seeds=(0, 1), n_bg=24):
    """How far to trust this prediction and its explanation. Three independent signals, each reported raw:

      outside_training     inputs beyond the central 98% of training data: the model is extrapolating
      member_spread_pct    disagreement between independently built models (max-min of their predictions, as %)
      attribution_rank_corr  Spearman correlation of Shapley rankings under two different random backgrounds
                             (an explanation that changes with the background is not telling you about the plant)
    Label: High / Medium / Low by transparent rules below. Rules are judgement, not calibration."""
    preds = np.array([float(m.predict(row)[0]) for m in models.values()])
    spread_pct = (math.exp(preds.max() - preds.min()) - 1.0) * 100.0
    outside = distribution_check(train, row)
    primary = next(iter(models.values()))
    phis = []
    for s in seeds:
        bg = background.sample(n=min(n_bg, len(background)), random_state=s)
        phis.append([shapley_groups(primary, row, bg)["phi"][g] for g in GROUP_ORDER])
    stability = _spearman(phis[0], phis[1])
    score = 0
    score += 0 if not outside else (1 if len(outside) == 1 else 2)
    score += 0 if spread_pct < 5 else (1 if spread_pct < 12 else 2)
    score += 0 if stability >= 0.9 else (1 if stability >= 0.7 else 2)
    label = "High" if score <= 1 else ("Medium" if score <= 3 else "Low")
    out = {"label": label, "score": score, "outside_training": outside, "member_spread_pct": spread_pct,
           "attribution_rank_corr": stability, "members": {k: float(v) for k, v in zip(models, preds)}}
    if interval is not None:
        lo, hi = interval
        out["interval_pct"] = [K.log_delta_to_pct(lo - float(primary.predict(row)[0])), K.log_delta_to_pct(hi - float(primary.predict(row)[0]))]
    return out
