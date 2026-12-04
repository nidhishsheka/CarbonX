"""Estimators on data whose true effect is known by construction, then on the simulator's planted truth."""
import math

import numpy as np
import pytest

from app.causal import did as DD
from app.causal import estimators as E
from app.causal import hte as H


def confounded(n=900, tau=-0.3, seed=0, strength=1.2):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    t = (rng.uniform(size=n) < 1 / (1 + np.exp(-strength * X[:, 0]))).astype(int)
    y = 1.5 * X[:, 0] + 0.5 * X[:, 1] + tau * t + rng.normal(0, 0.3, n)
    return X, y, t, tau


# ------------------------------------------------------------------------------------------- hand-computed pieces
def test_naive_is_the_difference_in_means():
    assert E.naive([1, 2, 5, 7], [0, 0, 1, 1]) == pytest.approx(6 - 1.5)


def test_smd_hand_computed_and_weighted():
    X = np.array([[1.0], [3.0], [0.0], [2.0], [4.0]])
    t = np.array([1, 1, 0, 0, 0])
    pooled = math.sqrt((2.0 + 4.0) / 2)                   # var of {1,3} = 2 ; var of {0,2,4} = 4 (sample)
    assert E.smd(X, t)[0] == pytest.approx((2.0 - 2.0) / pooled)
    assert E.smd(X, t, w=[1, 0, 0])[0] == pytest.approx((2.0 - 0.0) / pooled)       # all weight on the control at 0


def test_e_value_known_values():
    pt, bd = E.e_value(math.log(2.0))
    assert pt == pytest.approx(2 + math.sqrt(2)) and bd is None
    assert E.e_value(-math.log(2.0))[0] == pytest.approx(2 + math.sqrt(2))              # symmetric in direction
    assert E.e_value(0.0)[0] == pytest.approx(1.0)
    assert E.e_value(0.3, se_log=1.0)[1] == 1.0                                         # interval covers 0: no confounding needed
    assert E.e_value(0.5, se_log=0.01)[1] > 1.5


def test_overlap_counts_adopters_outside_control_range():
    ps = np.array([0.9, 0.3, 0.2, 0.3, 0.4])
    t = np.array([1, 1, 0, 0, 0])
    o = E.overlap(ps, t)
    assert o["adopters_outside_control_range"] == pytest.approx(0.5) and o["non_adopters"] == [0.2, 0.4]


def test_inputs_are_validated():
    with pytest.raises(ValueError):
        E.naive([1, 2], [1, 1])
    with pytest.raises(ValueError):
        E.naive([1, float("nan"), 3], [1, 0, 0])
    with pytest.raises(ValueError):
        E.naive([1, 2, 3], [1, 0])


def test_matching_on_a_perfect_pair_and_caliper_dropping():
    X = np.array([[0.0], [0.0], [5.0]])
    t = np.array([1, 0, 0])
    y = np.array([3.0, 1.0, 100.0])
    ps = np.array([0.5, 0.5, 0.05])
    est, info = E.matching(X, y, t, ps=ps)
    assert est == pytest.approx(2.0) and info["matched"] == 1 and info["dropped"] == 0
    t2 = np.array([1, 0, 0])
    ps2 = np.array([0.9, 0.05, 0.06])
    with pytest.raises(ValueError):
        E.matching(X, y, t2, ps=ps2, caliper_sd=1e-6)                                    # nothing inside the caliper


def test_ipw_with_known_propensity_hand_computed():
    X = np.zeros((4, 1))
    t = np.array([1, 0, 0, 1])
    y = np.array([10.0, 4.0, 8.0, 6.0])
    ps = np.array([0.5, 0.5, 0.75, 0.5])
    est, ess = E.ipw(X, y, t, ps=ps)
    w = np.array([1.0, 3.0])                                                              # e/(1-e) for the two controls
    assert est == pytest.approx(8.0 - (1 * 4 + 3 * 8) / 4) and ess == pytest.approx(16 / 10)


# ------------------------------------------------------------------------------------------- known data-generating process
def test_naive_is_biased_and_adjusted_estimators_recover_the_effect():
    X, y, t, tau = confounded()
    assert abs(E.naive(y, t) - tau) > 0.5
    assert abs(E.regression(X, y, t) - tau) < 0.06
    assert abs(E.imputation(X, y, t) - tau) < 0.06
    assert abs(E.ipw(X, y, t)[0] - tau) < 0.15
    assert abs(E.aipw(X, y, t) - tau) < 0.06
    assert abs(E.aipw(X, y, t, model="gbm") - tau) < 0.1
    assert abs(E.matching(X, y, t)[0] - tau) < 0.2


def test_aipw_is_doubly_robust():
    """Break the OUTCOME model (nonlinear truth, linear learner) and AIPW is still near-correct because the propensity model is right;
    the imputation estimator, which relies on the outcome model alone, is not."""
    rng = np.random.default_rng(1)
    n = 3000
    X = rng.normal(size=(n, 2))
    t = (rng.uniform(size=n) < 1 / (1 + np.exp(-X[:, 0]))).astype(int)
    y = 2 * np.sin(2.5 * X[:, 0]) + X[:, 1] ** 2 - 0.3 * t + rng.normal(0, 0.2, n)
    assert abs(E.imputation(X, y, t) + 0.3) > 0.12
    assert abs(E.aipw(X, y, t) + 0.3) < abs(E.imputation(X, y, t) + 0.3)


def test_balance_improves_after_weighting():
    X, y, t, _ = confounded()
    ps = E.fit_propensity(X, t)
    before = np.abs(E.smd(X, t)).max()
    after = np.abs(E.smd(X, t, ps[t == 0] / (1 - ps[t == 0]))).max()
    assert before > 0.5 and after < 0.15


def test_propensity_is_clipped_away_from_zero_and_one():
    X, y, t, _ = confounded(strength=8.0)
    ps = E.fit_propensity(X, t)
    assert ps.min() >= E.EPS and ps.max() <= 1 - E.EPS


def test_bootstrap_is_deterministic_and_covers_the_truth():
    X, y, t, tau = confounded(n=400)
    fn = lambda idx: E.aipw(X[idx], y[idx], t[idx])                                      # noqa: E731
    a = E.bootstrap(fn, t, B=40, seed=3)
    b = E.bootstrap(fn, t, B=40, seed=3)
    assert a == b and a["lo"] < E.aipw(X, y, t) < a["hi"] and a["se"] > 0 and a["failures"] == 0
    assert a["lo"] - 0.05 < tau < a["hi"] + 0.05


def test_bootstrap_refuses_to_report_when_most_draws_fail():
    t = np.array([1] * 10 + [0] * 10)

    def boom(idx):
        raise ValueError("degenerate")
    with pytest.raises(ValueError):
        E.bootstrap(boom, t, B=40)


# ------------------------------------------------------------------------------------------------ difference-in-differences
def synthetic_panel(n=80, T=48, effect=-0.2, trend=0.0, seed=0, noise=0.0, effect_by_cohort=None):
    rng = np.random.default_rng(seed)
    g = np.full(n, -1)
    g[: n // 2] = rng.integers(14, T - 14, n // 2)
    unit = rng.normal(0, 1, n)[:, None]
    time = np.cumsum(rng.normal(0, 0.05, T))[None, :]
    Y = unit + time + rng.normal(0, noise, (n, T))
    for i, gi in enumerate(g):
        if gi >= 0:
            eff = effect if effect_by_cohort is None else effect_by_cohort(gi)
            Y[i, gi + DD.RAMP:] += eff
            Y[i, :] += trend * (np.arange(T) - gi) / 12.0
    return Y, g


def test_event_study_recovers_a_noiseless_step_exactly():
    Y, g = synthetic_panel()
    by, _ = DD.event_study(Y, g)
    for e, v in by.items():
        assert v == pytest.approx(-0.2 if e >= DD.RAMP else 0.0, abs=1e-9), e
    assert DD.headline(by) == pytest.approx(-0.2)
    assert DD.pretrend(by) == (pytest.approx(0.0, abs=1e-9), pytest.approx(0.0, abs=1e-9))
    assert DD.twfe(Y, g) == pytest.approx(-0.2)


def test_level_differences_between_plants_do_not_matter():
    Y, g = synthetic_panel()
    shifted = Y + np.arange(len(g))[:, None] * 5.0
    assert DD.headline(DD.event_study(shifted, g)[0]) == pytest.approx(DD.headline(DD.event_study(Y, g)[0]))


def test_a_pre_trend_is_detected_and_the_adjustment_removes_it():
    Y, g = synthetic_panel(trend=-0.12)
    by, _ = DD.event_study(Y, g)
    _, slope = DD.pretrend(by)
    assert slope == pytest.approx(-0.12 / 12, rel=0.05)
    assert DD.headline(by) < -0.2 - 0.05                                                   # biased away from the truth
    assert DD.pretrend_adjusted(by) == pytest.approx(-0.2, abs=0.01)


def test_twfe_is_biased_by_heterogeneous_cohort_effects_but_the_event_study_is_not():
    """Early adopters get a big effect, late adopters a small one. TWFE leans on already-adopted plants as controls."""
    Y, g = synthetic_panel(effect_by_cohort=lambda gi: -0.4 if gi < 26 else -0.05, seed=2)
    by, _ = DD.event_study(Y, g)
    adopt = g[g >= 0]
    truth = float(np.mean([-0.4 if x < 26 else -0.05 for x in adopt]))
    assert abs(DD.headline(by) - truth) < 0.03
    assert abs(DD.twfe(Y, g) - truth) > abs(DD.headline(by) - truth)


def test_did_validates_inputs():
    Y, g = synthetic_panel()
    with pytest.raises(ValueError):
        DD.event_study(Y, np.full(len(g), 20))                                              # nobody never adopts
    with pytest.raises(ValueError):
        DD.event_study(Y[:, :10], g)
    bad = Y.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        DD.event_study(bad, g)
    with pytest.raises(ValueError):
        DD.twfe(Y, np.full(len(g), -1))


def test_did_bootstrap_is_deterministic_and_wider_with_noise():
    Y, g = synthetic_panel(noise=0.1, seed=4)
    a = DD.bootstrap(Y, g, DD.headline_of, B=40, seed=1)
    assert a == DD.bootstrap(Y, g, DD.headline_of, B=40, seed=1)
    assert a["lo"] < -0.2 < a["hi"] + 0.03 and a["se"] > 0
    Yq, gq = synthetic_panel(noise=0.0, seed=4)
    assert DD.bootstrap(Yq, gq, DD.headline_of, B=40, seed=1)["se"] < a["se"]


# ----------------------------------------------------------------------------------------------------------- heterogeneity
def hetero(n=800, seed=0, het=True):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    t = (rng.uniform(size=n) < 1 / (1 + np.exp(-0.7 * X[:, 0]))).astype(int)
    tau = -0.2 + (-0.3 * np.tanh(2 * X[:, 1]) if het else 0.0)
    y = X[:, 0] + 0.3 * X[:, 2] + tau * t + rng.normal(0, 0.2, n)
    return X, y, t, tau


def test_dr_learner_finds_real_heterogeneity_and_the_calibration_test_agrees():
    X, y, t, tau = hetero()
    phi, *_ = H.pseudo_outcomes(X, y, t)
    oof, full = H.fit_cate(X, phi)
    cal = H.calibration(phi, oof)
    assert 0.6 < cal["slope"] < 1.5 and cal["z"] > 4
    q = H.rank_quality(oof, tau)
    assert q["pearson"] > 0.8 and q["rmse"] < q["rmse_constant"]
    imp = H.importances(full, X, phi, ["x0", "x1", "x2"])
    assert max(imp, key=imp.get) == "x1" and imp["x1"] > 0.6


def test_calibration_test_does_not_invent_heterogeneity():
    X, y, t, tau = hetero(het=False, seed=3)
    phi, *_ = H.pseudo_outcomes(X, y, t)
    oof, _ = H.fit_cate(X, phi)
    cal = H.calibration(phi, oof)
    assert abs(cal["ate"] - (-0.2)) < 0.06 and cal["z"] < 3


def test_calibration_is_exactly_one_when_prediction_equals_the_target():
    rng = np.random.default_rng(0)
    phi = rng.normal(size=50)
    cal = H.calibration(phi, phi)
    assert cal["slope"] == pytest.approx(1.0) and cal["ate"] == pytest.approx(phi.mean())


def test_rank_quality_hand_computed():
    q = H.rank_quality([1, 2, 3, 4], [10, 20, 30, 40])
    assert q["pearson"] == pytest.approx(1.0) and q["spearman"] == pytest.approx(1.0)
    q = H.rank_quality([1, 2, 3, 4], [4, 3, 2, 1])
    assert q["spearman"] == pytest.approx(-1.0) and q["rmse"] == pytest.approx(math.sqrt(np.mean(np.square([-3, -1, 1, 3]))))
    assert H.rank_quality([1, 1, 1], [1, 2, 3])["pearson"] != H.rank_quality([1, 1, 1], [1, 2, 3])["pearson"]     # NaN, not a crash


def test_pseudo_outcomes_need_enough_units():
    X = np.zeros((10, 2))
    t = np.array([1, 1] + [0] * 8)
    with pytest.raises(ValueError):
        H.pseudo_outcomes(X, np.zeros(10), t)


def test_bootstrap_keeps_the_adopter_and_non_adopter_counts_fixed():
    t = np.array([1] * 7 + [0] * 33)
    seen = set()

    def fn(idx):
        seen.add((int(t[idx].sum()), len(idx)))
        return 0.0
    E.bootstrap(fn, t, B=30, seed=0)
    assert seen == {(7, 40)}
    g = np.array([20] * 7 + [-1] * 33)
    seen.clear()
    DD.bootstrap(np.zeros((40, 48)), g, lambda Yb, gb: (seen.add(int((gb >= 0).sum())) or 0.0), B=30, seed=0)
    assert seen == {7}


def test_pseudo_outcomes_are_doubly_robust_when_the_outcome_model_is_wrong():
    """With a deliberately misspecified (linear) outcome model the inverse-probability correction is what keeps the average effect right."""
    rng = np.random.default_rng(1)
    n = 3000
    X = rng.normal(size=(n, 2))
    t = (rng.uniform(size=n) < 1 / (1 + np.exp(-X[:, 0]))).astype(int)
    y = 2 * np.sin(2.5 * X[:, 0]) + X[:, 1] ** 2 - 0.3 * t + rng.normal(0, 0.2, n)
    phi, mu0, mu1, e = H.pseudo_outcomes(X, y, t)
    assert abs(phi.mean() + 0.3) < 0.1
    assert abs(phi.mean() + 0.3) < abs((mu1 - mu0).mean() + 0.3) + 0.05
    assert e.min() >= E.EPS and e.max() <= 1 - E.EPS
    naive_pseudo = mu1 - mu0 + t * (y - mu1) - (1 - t) * (y - mu0)                       # same formula without the 1/e weights
    assert abs(phi.mean() + 0.3) < abs(naive_pseudo.mean() + 0.3)


def test_calibration_standard_error_matches_an_independent_hc1_computation():
    rng = np.random.default_rng(2)
    n = 40
    tau = rng.normal(size=n)
    phi = 0.7 * tau + rng.normal(size=n) * (1 + np.abs(tau))
    cal = H.calibration(phi, tau)
    d = tau - tau.mean()
    A = np.column_stack([np.ones(n), d])
    beta = np.linalg.solve(A.T @ A, A.T @ phi)
    r = phi - A @ beta
    var = np.linalg.inv(A.T @ A) @ (A.T @ np.diag(r ** 2) @ A) @ np.linalg.inv(A.T @ A) * n / (n - 2)
    assert cal["slope"] == pytest.approx(beta[1]) and cal["slope_se"] == pytest.approx(math.sqrt(var[1, 1]))
