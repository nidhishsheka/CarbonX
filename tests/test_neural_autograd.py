"""The autograd engine: every operation against finite differences, plus hand-computed values and graph-structure edge cases."""
import numpy as np
import pytest

from app.neural import autograd as A
from app.neural.autograd import Tensor, check_gradients, param

RNG = np.random.default_rng(0)


def p(*shape, scale=1.0):
    return param(RNG.normal(0, scale, size=shape))


def grad_ok(fn, *params, tol=1e-5):
    assert check_gradients(fn, list(params)) < tol


def test_add_mul_sub_div_with_broadcasting():
    a, b, c = p(4, 3), p(1, 3), p(4, 1)
    grad_ok(lambda: ((a + b) * c - a / (b * b + 2.0)).sum(), a, b, c)
    grad_ok(lambda: (1.5 - a * 2.0 + 3.0).mean(), a)


def test_power_exp_abs_maximum():
    a = param(np.abs(RNG.normal(size=(3, 3))) + 0.5)
    grad_ok(lambda: (a ** 3.0 + (a ** -0.5) + a.exp()).sum(), a)
    b = p(3, 3)
    grad_ok(lambda: (b * 1.0 + 0.3).abs().sum(), b)
    c, d = p(5), p(5)
    grad_ok(lambda: c.maximum(d).sum(), c, d)


def test_matmul_2d_3d_and_broadcast_batches():
    a, w, b = p(5, 3), p(3, 4), p(1, 4)
    grad_ok(lambda: (a @ w + b).tanh().sum(), a, w, b)
    q, k = p(2, 1, 4), p(2, 4, 6)
    grad_ok(lambda: (q @ k).sum(), q, k)
    bm, w2 = p(2, 3, 4), p(4, 3)
    grad_ok(lambda: (bm @ w2).tanh().sum(), bm, w2)

def test_reductions_and_shape_ops():
    a = p(3, 4, 2)
    grad_ok(lambda: (a.sum(axis=1) * 2.0).sum() + a.mean(axis=-1).sum() + a.sum(axis=0, keepdims=True).sum(), a)
    v = np.array([[0.5], [-1.5]])
    grad_ok(lambda: (a.reshape(12, 2) @ v).tanh().sum(), a)
    grad_ok(lambda: (a.transpose(2, 0, 1) * np.arange(24.0).reshape(2, 3, 4)).sum(), a)
    grad_ok(lambda: (a[:, 1:3, 0] ** 2.0).sum() + a[0].sum(), a)


def test_nonlinearities():
    a = p(4, 5)
    for fn in (lambda x: x.sigmoid(), lambda x: x.tanh(), lambda x: x.elu(), lambda x: x.softmax(axis=-1) * x.tanh(), lambda x: x.softmax(axis=0)):
        grad_ok(lambda fn=fn: (fn(a) * np.linspace(0.5, 2, 20).reshape(4, 5)).sum(), a)
    r = param(np.array([[-1.2, 0.7, 2.0], [0.3, -0.4, 1.1]]))
    grad_ok(lambda: (r.relu() * 3.0).sum(), r)


def test_concat_stack_layernorm_and_losses():
    a, b = p(3, 2), p(3, 4)
    grad_ok(lambda: (A.concat([a, b], axis=-1) ** 2.0).sum(), a, b)
    c, d = p(3, 4), p(3, 4)
    grad_ok(lambda: (A.stack([c, d], axis=1).tanh() * np.arange(24.0).reshape(3, 2, 4)).sum(), c, d)
    x, g, bb = p(5, 6), param(np.ones((1, 6)) * 1.3), p(1, 6)
    grad_ok(lambda: (A.layer_norm(x, g, bb) * np.arange(30.0).reshape(5, 6)).sum(), x, g, bb)
    pred = p(6, 1)
    grad_ok(lambda: A.mse(pred, RNG.normal(size=(6, 1)) * 0 + np.arange(6.0).reshape(6, 1)), pred)
    grad_ok(lambda: A.pinball(pred, np.arange(6.0).reshape(6, 1) * 0.37, 0.8), pred)


# ---------------------------------------------------------------------------------------------------- values
def test_forward_values_hand_computed():
    x = Tensor([[1.0, 2.0], [3.0, 4.0]])
    assert (x @ Tensor([[1.0], [1.0]])).data.ravel().tolist() == [3.0, 7.0]
    assert x.softmax(axis=-1).data[0].sum() == pytest.approx(1.0)
    assert Tensor([0.0]).sigmoid().data[0] == 0.5 and Tensor([0.0]).tanh().data[0] == 0.0
    assert Tensor([-1.0, 2.0]).relu().data.tolist() == [0.0, 2.0]
    assert Tensor([-1.0]).elu().data[0] == pytest.approx(np.exp(-1) - 1)
    assert A.mse(Tensor([1.0, 3.0]), np.array([0.0, 0.0])).data == pytest.approx(5.0)
    mu = A.layer_norm(Tensor([[1.0, 2.0, 3.0, 4.0]]), Tensor(np.ones((1, 4))), Tensor(np.zeros((1, 4)))).data
    assert mu.mean() == pytest.approx(0.0, abs=1e-9) and mu.std() == pytest.approx(1.0, abs=1e-3)


def test_pinball_loss_is_minimised_at_the_quantile():
    y = np.arange(1.0, 101.0).reshape(-1, 1)
    def loss(c, q):
        return float(A.pinball(Tensor(np.full((100, 1), c)), y, q).data)
    for q in (0.1, 0.5, 0.9):
        best = min(np.linspace(1, 100, 397), key=lambda c: loss(c, q))
        assert best == pytest.approx(100 * q, abs=1.5)
    assert A.pinball(Tensor([[1.0]]), np.array([[3.0]]), 0.9).data == pytest.approx(0.9 * 2.0)     # under-forecast costs q
    assert A.pinball(Tensor([[5.0]]), np.array([[3.0]]), 0.9).data == pytest.approx(0.1 * 2.0)     # over-forecast costs 1-q


# ----------------------------------------------------------------------------------------------- graph behaviour
def test_a_variable_used_twice_accumulates_gradient():
    x = param([3.0])
    (x * x + x).sum().backward()
    assert x.grad[0] == pytest.approx(2 * 3.0 + 1.0)


def test_diamond_graph_order():
    x = param([2.0])
    a = x * 3.0
    b = a * a
    c = a + b
    c.sum().backward()                                           # d/dx (3x + 9x^2) = 3 + 18x
    assert x.grad[0] == pytest.approx(3 + 18 * 2.0)


def test_very_deep_graphs_do_not_hit_the_recursion_limit():
    x = param([1.0])
    y = x
    for _ in range(5000):
        y = y + x * 0.001
    y.sum().backward()
    assert x.grad[0] == pytest.approx(1 + 5000 * 0.001)


def test_backward_needs_a_scalar_and_constants_get_no_gradient():
    with pytest.raises(ValueError):
        (param([1.0, 2.0]) * 2.0).backward()
    c = Tensor([1.0, 2.0])
    w = param([3.0, 4.0])
    (c * w).sum().backward()
    assert c.grad is None and w.grad.tolist() == [1.0, 2.0]


def test_gradient_check_catches_a_wrong_gradient():
    class Bad(Tensor):
        pass
    w = param([1.0, 2.0, 3.0])
    def broken():
        out = Tensor(w.data ** 2, (w,))
        out._back = lambda g: w._acc(g * 3.0 * w.data)           # should be 2w
        return out.sum()
    assert check_gradients(broken, [w]) > 0.1


def test_unbroadcast_shapes():
    g = np.ones((4, 3))
    assert A._unbroadcast(g, (1, 3)).tolist() == [[4.0, 4.0, 4.0]]
    assert A._unbroadcast(g, (4, 1)).tolist() == [[3.0]] * 4
    assert A._unbroadcast(g, (3,)).tolist() == [4.0, 4.0, 4.0]


def test_left_operand_broadcast_gradient_is_summed_back_to_its_shape():
    a, b = p(1, 3), p(4, 3)
    grad_ok(lambda: (a * b).sum(), a, b)
    a.zero_grad(); b.zero_grad()
    (a * b).sum().backward()
    assert a.grad.shape == (1, 3) and b.grad.shape == (4, 3)
    assert np.allclose(a.grad, b.data.sum(axis=0, keepdims=True))
