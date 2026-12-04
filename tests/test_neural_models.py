"""LSTM, GRU and TFT-lite: gradients of every parameter, hand-computed cell steps, structure, and the trainer."""
import numpy as np
import pytest

from app.neural import autograd as A
from app.neural import models as M
from app.neural import train as TR
from app.neural.autograd import Tensor, param

RNG = np.random.default_rng(3)


def batch(B=4, W=5, F=6, K=3):
    return RNG.normal(size=(B, W, F)), RNG.normal(size=(B, K))


def worst_grad_error(model, X, K, y, loss):
    ps = model.params()
    f = lambda: loss(model.forward(X, K)[0], y)               # noqa: E731
    for q in ps.values():
        q.zero_grad()
    f().backward()
    worst = {}
    for name, q in ps.items():
        a = q.grad if q.grad is not None else np.zeros_like(q.data)
        n = A.numerical_grad(f, q)
        worst[name] = float(np.max(np.abs(a - n) / np.maximum(np.abs(a) + np.abs(n), 1e-5)))
    return worst


@pytest.mark.parametrize("kind", ["lstm", "gru"])
def test_recurrent_gradients_for_every_parameter(kind):
    X, K = batch()
    m = M.build(kind, 6, 3, hidden=5, seed=1)
    worst = worst_grad_error(m, X, K, RNG.normal(size=(4, 1)), A.mse)
    assert max(worst.values()) < 1e-4, worst


def test_tft_gradients_for_every_parameter():
    X, K = batch()
    m = M.build("tft", 6, 3, hidden=5, seed=1)
    worst = worst_grad_error(m, X, K, RNG.normal(size=(4, 3)), A.mse)
    assert max(worst.values()) < 1e-3, worst
    assert len(worst) > 30                                                    # every block really is in the parameter dict


def test_tft_quantile_loss_gradients():
    X, K = batch()
    m = M.build("tft", 6, 3, hidden=4, seed=2)
    y = RNG.normal(size=(4, 1))
    loss = lambda out, yy: TR.loss_fn(m, out, yy)             # noqa: E731
    worst = worst_grad_error(m, X, K, y, loss)
    assert max(worst.values()) < 1e-3, worst


def test_lstm_cell_one_step_hand_computed():
    cell = M.LSTMCell(np.random.default_rng(0), 1, 1)
    cell.W.data[...] = 0.0
    cell.b.data[...] = 0.0                                                    # all gates = sigmoid(0) = 0.5, g = tanh(0) = 0
    h, c = cell(Tensor([[7.0]]), cell.init_state(1))
    assert c.data[0, 0] == 0.0 and h.data[0, 0] == 0.0
    cell.b.data[0, 2] = 1.0                                                   # candidate g = tanh(1)
    h, c = cell(Tensor([[7.0]]), cell.init_state(1))
    assert c.data[0, 0] == pytest.approx(0.5 * np.tanh(1.0)) and h.data[0, 0] == pytest.approx(0.5 * np.tanh(0.5 * np.tanh(1.0)))
    cell2 = M.LSTMCell(np.random.default_rng(0), 1, 1)
    assert cell2.b.data[0, 1] == 1.0 and cell2.b.data[0, 0] == 0.0           # forget gate starts open


def test_gru_cell_one_step_hand_computed():
    cell = M.GRUCell(np.random.default_rng(0), 1, 1)
    for q in (cell.Wrz, cell.brz, cell.Wn, cell.bn):
        q.data[...] = 0.0
    cell.bn.data[0, 0] = 1.0                                                  # n = tanh(1); r = z = 0.5
    h = cell(Tensor([[9.0]]), Tensor([[0.8]]))
    assert h.data[0, 0] == pytest.approx(0.5 * np.tanh(1.0) + 0.5 * 0.8)


def test_output_shapes_and_tft_side_information():
    X, K = batch(B=7, W=9, F=6, K=3)
    for kind, nout in (("lstm", 1), ("gru", 1), ("tft", 3)):
        out, aux = M.build(kind, 6, 3, hidden=6).forward(X, K)
        assert out.shape == (7, nout)
    assert aux["attention"].shape == (7, 9) and np.allclose(aux["attention"].sum(axis=1), 1.0)
    assert aux["selection"].shape == (7, 6) and np.allclose(aux["selection"].sum(axis=1), 1.0)


def test_models_are_deterministic_for_a_seed_and_differ_across_seeds():
    X, K = batch()
    a = M.build("gru", 6, 3, 5, seed=4).forward(X, K)[0].data
    b = M.build("gru", 6, 3, 5, seed=4).forward(X, K)[0].data
    c = M.build("gru", 6, 3, 5, seed=5).forward(X, K)[0].data
    assert np.array_equal(a, b) and not np.allclose(a, c)


def test_the_forecast_depends_only_on_the_window_and_known_covariates():
    X, K = batch()
    m = M.build("tft", 6, 3, 5, seed=0)
    base = m.forward(X, K)[0].data.copy()
    assert np.array_equal(m.forward(X.copy(), K.copy())[0].data, base)
    X2 = X.copy()
    X2[:, 0, :] += 1.0                                                          # the OLDEST month matters (it is in the window)...
    assert not np.allclose(m.forward(X2, K)[0].data, base)
    # ...and row i's output must not depend on row j (no leakage across the batch)
    X3 = X.copy()
    X3[1:] = RNG.normal(size=X3[1:].shape)
    assert np.allclose(m.forward(X3, K)[0].data[0], base[0])


def test_unknown_model_kind():
    with pytest.raises(ValueError):
        M.build("transformer", 3, 3)


# ------------------------------------------------------------------------------------------------------ training
def test_adam_first_step_moves_each_parameter_by_lr_against_the_gradient():
    w = param([1.0, -2.0])
    w.grad = np.array([0.5, -4.0])
    TR.Adam([w], lr=0.1, weight_decay=0.0).step()
    assert w.data == pytest.approx([1.0 - 0.1, -2.0 + 0.1], rel=1e-6)           # bias-corrected first step is lr * sign(g)


def test_adam_weight_decay_pulls_toward_zero():
    w = param([2.0])
    w.grad = np.array([0.0])
    TR.Adam([w], lr=0.1, weight_decay=0.5).step()
    assert w.data[0] < 2.0


def test_gradient_clipping_scales_to_the_requested_norm():
    a, b = param([0.0]), param([0.0])
    a.grad, b.grad = np.array([3.0]), np.array([4.0])
    norm = TR.clip_global_norm([a, b], 1.0)
    assert norm == pytest.approx(5.0) and np.hypot(a.grad[0], b.grad[0]) == pytest.approx(1.0)
    c = param([0.0])
    c.grad = np.array([0.2])
    TR.clip_global_norm([c], 1.0)
    assert c.grad[0] == 0.2                                                        # small gradients are left alone


def toy(n, seed):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 6, 3))
    K = r.normal(size=(n, 2))
    y = (X[:, -1, 0] * 0.8 - X[:, -2, 1] * 0.5 + 0.3 * K[:, 0]).reshape(-1, 1) + r.normal(0, 0.05, (n, 1))
    return X, K, y


@pytest.mark.parametrize("kind", ["lstm", "gru", "tft"])
def test_every_model_learns_a_simple_sequence_rule(kind):
    tr, va, te = toy(400, 0), toy(100, 1), toy(200, 2)
    m = M.build(kind, 3, 2, hidden=8, seed=0)
    before = TR.evaluate_loss(m, *te)
    hist = TR.fit(m, tr, va, epochs=25, batch=64, lr=5e-3, patience=8)
    after = TR.evaluate_loss(m, *te)
    assert after < 0.5 * before and hist["val"][hist["best_epoch"]] == min(hist["val"])


def test_early_stopping_restores_the_best_validation_weights():
    tr, va, _ = toy(200, 0), toy(60, 1), None
    m = M.build("gru", 3, 2, hidden=6, seed=0)
    hist = TR.fit(m, tr, va, epochs=60, batch=32, lr=2e-2, patience=2)
    assert hist["stopped_epoch"] < 59 and hist["best_epoch"] <= hist["stopped_epoch"]
    assert TR.evaluate_loss(m, *va) == pytest.approx(hist["best_val"], rel=1e-6)


def test_fit_rejects_empty_sets_and_is_deterministic():
    m = M.build("gru", 3, 2, hidden=4)
    tr = toy(50, 0)
    with pytest.raises(ValueError):
        TR.fit(m, tr, (tr[0][:0], tr[1][:0], tr[2][:0]))
    a, b = M.build("lstm", 3, 2, 4, seed=1), M.build("lstm", 3, 2, 4, seed=1)
    h1 = TR.fit(a, tr, toy(30, 1), epochs=3, seed=7)
    h2 = TR.fit(b, tr, toy(30, 1), epochs=3, seed=7)
    assert h1["train"] == h2["train"]


def test_quantile_head_learns_calibrated_quantiles_of_noise():
    r = np.random.default_rng(0)
    X = np.zeros((600, 3, 2))
    K = np.zeros((600, 1))
    y = r.normal(size=(600, 1))
    m = M.build("tft", 2, 1, hidden=6, seed=0)
    TR.fit(m, (X, K, y), (X[:100], K[:100], y[:100]), epochs=60, lr=1e-2, patience=15)
    out, _ = TR.predict(m, X[:5], K[:5])
    q10, q50, q90 = out[0]
    assert q10 < q50 < q90 and q90 - q10 > 1.5 and abs(q50) < 0.4


def test_gru_update_gate_blends_old_state_and_candidate_with_the_right_weights():
    cell = M.GRUCell(np.random.default_rng(0), 1, 1)
    for q in (cell.Wrz, cell.brz, cell.Wn, cell.bn):
        q.data[...] = 0.0
    cell.brz.data[0, 1] = 1.0                                                 # z = sigmoid(1) != 0.5
    cell.bn.data[0, 0] = 0.5
    z = 1 / (1 + np.exp(-1.0))
    h = cell(Tensor([[0.0]]), Tensor([[0.8]]))
    assert h.data[0, 0] == pytest.approx((1 - z) * np.tanh(0.5) + z * 0.8)


def test_lstm_cell_state_mixes_old_state_with_forget_gate_and_candidate_with_input_gate():
    cell = M.LSTMCell(np.random.default_rng(0), 1, 1)
    cell.W.data[...] = 0.0
    cell.b.data[...] = 0.0
    cell.b.data[0, 1] = 1.0                                                   # f = sigmoid(1), i = 0.5
    cell.b.data[0, 2] = 0.7                                                   # g = tanh(0.7)
    f = 1 / (1 + np.exp(-1.0))
    h, c = cell(Tensor([[0.0]]), (Tensor([[0.0]]), Tensor([[0.6]])))
    assert c.data[0, 0] == pytest.approx(f * 0.6 + 0.5 * np.tanh(0.7))
    assert h.data[0, 0] == pytest.approx(0.5 * np.tanh(c.data[0, 0]))


def test_grn_skip_connection_carries_the_input():
    g = M.GRN(np.random.default_rng(0), 4, 3, 4)
    g.l2.W.data[...] = 0.0
    g.l2.b.data[...] = 0.0                                                    # glu = 0: output is LayerNorm(x) exactly
    x = RNG.normal(size=(5, 4))
    out = g(Tensor(x)).data
    ref = (x - x.mean(1, keepdims=True)) / np.sqrt(x.var(1, keepdims=True) + 1e-5)
    assert np.allclose(out, ref, atol=1e-4)
    g2 = M.GRN(np.random.default_rng(0), 4, 3, 2)                             # projected skip
    g2.l2.W.data[...] = 0.0
    g2.l2.b.data[...] = 0.0
    a = g2(Tensor(x)).data.copy()
    g2.skip.W.data += 1.0 * RNG.normal(size=g2.skip.W.data.shape)
    assert not np.allclose(a, g2(Tensor(x)).data)


def test_trainer_shuffles_minibatches_but_covers_every_row_each_epoch():
    X, K = RNG.normal(size=(40, 4, 6)), RNG.normal(size=(40, 3))
    y = RNG.normal(size=(40, 1))
    m = M.build("gru", 6, 3, 4, seed=0)
    seen, orig = [], m.forward

    def spy(Xb, Kb):
        seen.append(Xb.copy())
        return orig(Xb, Kb)
    m.forward = spy
    TR.fit(m, (X, K, y), (X[:8], K[:8], y[:8]), epochs=1, batch=10, seed=0)
    first = np.concatenate(seen[:4])
    assert not np.array_equal(first, X)                                       # shuffled
    assert sorted(map(tuple, first[:, 0, :].round(9))) == sorted(map(tuple, X[:, 0, :].round(9)))
