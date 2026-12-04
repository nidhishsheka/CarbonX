"""Causal study of renewable-electricity adoption across the recorded plants: did adopting REDUCE emissions intensity, and for whom?

Pipeline (all on observable tables only, nothing from Sim_*):
  1. data       Study -> cross-section (plant covariates from the first 12 months, outcome over the last 12) and a plant x month panel
  2. design     the causal graph, which variables it says to adjust for, and whether any valid set exists
  3. estimates  naive, regression, imputation, matching, IPW, AIPW (two covariate sets) + difference-in-differences (3 flavours)
  4. checks     covariate balance before/after, propensity overlap, placebo pre-period, E-value
  5. hte        who benefits most (cross-fitted DR-learner) with a calibration test that guards against reading noise as a ranking
Results are cached per database fingerprint: a study takes a few seconds and the data only changes when plants are recorded.
"""
import numpy as np

from .. import dialect

from ..causal import dag as G
from ..causal import data as CD
from ..causal import did as DD
from ..causal import estimators as E
from ..causal import hte as H
from .jsonutil import clean

MODIFIERS = ["base_elec_share", "grid_factor", "mgmt_score", "age_years", "automation", "log_capacity", "base_util"]
DEFAULT_B = 60
MAX_B = 400

_CACHE = {}


def _fingerprint(conn, B, seed):
    row = conn.execute("SELECT COUNT(*), COALESCE(SUM(production_t + electricity_kwh), 0) FROM Ops_Period").fetchone()
    ev = conn.execute("SELECT COUNT(*) FROM Ops_Event").fetchone()[0]
    path = dialect.database_id(conn)
    return (path, int(row[0]), round(float(row[1]), 3), int(ev), B, seed)


def _row(name, est, ci, assumption, covariates, note=""):
    lo, hi = (ci["lo"], ci["hi"]) if ci else (None, None)
    return {"method": name, "covariates": covariates, "effect_log": est, "effect_pct": CD.pct(est), "se": ci["se"] if ci else None,
            "lo_pct": CD.pct(lo) if ci else None, "hi_pct": CD.pct(hi) if ci else None, "assumption": assumption, "note": note}


ASSUME = {
    "naive": "Adoption is as good as random. It is not: modern, well-managed plants adopt more.",
    "regression": "Outcome is linear in the covariates and the effect is the same for every plant.",
    "imputation": "The no-adoption outcome model, learned from non-adopters, is right for adopters too.",
    "matching": "No unmeasured confounding, and every adopter has a comparable non-adopter.",
    "ipw": "No unmeasured confounding, and the propensity model is right.",
    "aipw": "No unmeasured confounding, and EITHER the propensity model OR the outcome model is right.",
    "did": "Without adoption, adopters and never-adopters would have moved in parallel. Fixed differences between plants (even hidden ones) are allowed.",
    "did_adj": "As DiD, but any pre-adoption trend difference is assumed to have continued in a straight line.",
    "twfe": "As DiD, plus constant effects across cohorts (already-adopted plants serve as controls).",
}


def causal_study(conn, B=DEFAULT_B, seed=0):
    B = int(min(max(B, 20), MAX_B))
    key = _fingerprint(conn, B, seed)
    if key in _CACHE:
        return _CACHE[key]
    try:
        st = CD.Study(conn)
        df = st.cross_section()
    except CD.CausalDataError as e:
        return {"available": False, "message": str(e)}
    out = _study(st, df, B, seed)
    _CACHE.clear()
    _CACHE[key] = out
    return out


def _study(st, df, B, seed):
    y, t = df.y.to_numpy(), df.t.to_numpy()
    res = {"available": True, "n_plants": int(len(df)), "adopters": int(t.sum()), "non_adopters": int((1 - t).sum()),
           "excluded": st.excluded, "bootstrap_draws": B, "outcome": "log regulated emissions intensity (kg CO2e per tonne), last 12 months"}

    # ------------------------------------------------------------------ design
    g_obs, g_hid = G.carbonx_dag(), G.carbonx_dag(hidden_confounder=True)
    sets = g_obs.adjustment_sets("T", "Y")
    res["dag"] = {"svg": g_obs.to_svg(highlight=sets[0] if sets else ()), "svg_hidden": g_hid.to_svg(highlight=("U_skill",)),
                  "adjustment_sets": [sorted(s) for s in sets], "hidden_adjustment_sets": g_hid.adjustment_sets("T", "Y"),
                  "mediators": sorted(g_obs.mediators("T", "Y")), "explain": g_obs.explain("T", "Y", sets[0] if sets else ()),
                  "explain_bad": g_obs.explain("T", "Y", {"scope2_share"})}

    # --------------------------------------------------------- cross-section estimates
    rows, balance, ov, matchinfo = [], {}, {}, {}
    for proxy in (False, True):
        cols = CD.covariate_names(df, proxy)
        X, names = CD.design(df, cols)
        tag = "structural + pre-period outcome" if proxy else "structural"
        ps = E.fit_propensity(X, t)
        w = ps[t == 0] / (1 - ps[t == 0])
        if not proxy:
            balance = {"names": names, "before": E.smd(X, t).tolist(), "after_ipw": E.smd(X, t, w).tolist()}
            ov = E.overlap(ps, t)
            ov["ess_controls"] = E.ipw(X, y, t, ps)[1]
            ov["propensity_adopters"], ov["propensity_non_adopters"] = ps[t == 1].tolist(), ps[t == 0].tolist()
        specs = [("naive", lambda yy, tt, XX: E.naive(yy, tt)), ("regression", lambda yy, tt, XX: E.regression(XX, yy, tt)),
                 ("imputation", lambda yy, tt, XX: E.imputation(XX, yy, tt)), ("matching", lambda yy, tt, XX: E.matching(XX, yy, tt)[0]),
                 ("ipw", lambda yy, tt, XX: E.ipw(XX, yy, tt)[0]), ("aipw", lambda yy, tt, XX: E.aipw(XX, yy, tt))]
        for name, fn in specs:
            if name == "naive" and proxy:
                continue
            est = fn(y, t, X)
            ci = E.bootstrap(lambda idx, fn=fn, X=X: fn(y[idx], t[idx], X[idx]), t, B=B, seed=seed)
            note = ""
            if name == "matching":
                _, info = E.matching(X, y, t, ps=ps)
                matchinfo[tag] = info
                note = f"{info['matched']} matched, {info['dropped']} dropped, controls reused up to {info['max_control_reuse']}x"
            rows.append(_row(name, est, ci, ASSUME[name], "none" if name == "naive" else tag, note))
    res["estimates"] = rows
    res["balance"], res["overlap"], res["matching"] = balance, ov, matchinfo

    # ------------------------------------------------------------------------- DiD
    Y, gm, _ids, _sec = st.panel()
    by_e, _ = DD.event_study(Y, gm)
    head, (placebo, slope), adj, tw = DD.headline(by_e), DD.pretrend(by_e), DD.pretrend_adjusted(by_e), DD.twfe(Y, gm)
    did_rows = []
    for name, est, fn in (("did", head, DD.headline_of), ("did_adj", adj, DD.adjusted_of), ("twfe", tw, DD.twfe)):
        ci = DD.bootstrap(Y, gm, fn, B=B, seed=seed)
        did_rows.append(_row(name, est, ci, ASSUME[name], "plant fixed effects", {"did": "never-adopters as controls", "did_adj": "pre-trend extrapolated",
                                                                               "twfe": "uses already-adopted plants as controls"}[name]))
    pci = DD.bootstrap(Y, gm, lambda Yb, gb: DD.pretrend(DD.event_study(Yb, gb)[0])[0], B=B, seed=seed + 1)
    sci = DD.bootstrap(Y, gm, lambda Yb, gb: DD.pretrend(DD.event_study(Yb, gb)[0])[1], B=B, seed=seed + 2)
    res["did"] = {"rows": did_rows, "event_time": sorted(by_e), "att": [by_e[e] for e in sorted(by_e)],
                  "placebo": placebo, "placebo_lo": pci["lo"], "placebo_hi": pci["hi"], "slope_per_month": slope,
                  "slope_lo": sci["lo"], "slope_hi": sci["hi"],
                  "parallel_trends_ok": bool(sci["lo"] <= 0.0 <= sci["hi"] and pci["lo"] <= 0.0 <= pci["hi"])}
    res["estimates"] += did_rows

    # ----------------------------------------------------------------- sensitivity
    best = next(r for r in rows if r["method"] == "aipw" and r["covariates"] != "structural")
    ev_pt, ev_bd = E.e_value(best["effect_log"], best["se"])
    res["e_value"] = {"point": ev_pt, "ci_bound": ev_bd, "for": "aipw + pre-period outcome"}

    # ------------------------------------------------------------------------ HTE
    X, _ = CD.design(df, CD.covariate_names(df, True))
    phi, _, _, _ = H.pseudo_outcomes(X, y, t, seed=seed)
    M = df[MODIFIERS].to_numpy(float)
    oof, full = H.fit_cate(M, phi, seed=seed)
    cal = H.calibration(phi, oof)
    imp = H.importances(full, M, phi, MODIFIERS, seed=seed)
    adopt = np.where(t == 1)[0]
    res["hte"] = {"calibration": cal, "heterogeneity_detected": bool(cal["slope"] > 1.96 * cal["slope_se"]), "importance": imp,
                  "adopters": [{"est_id": int(df.index[i]), "tau_pct": CD.pct(oof[i]), "elec_share": float(df.base_elec_share.iloc[i]),
                                "grid_factor": float(df.grid_factor.iloc[i])} for i in adopt],
                  "modifiers": MODIFIERS}
    return clean(res)
