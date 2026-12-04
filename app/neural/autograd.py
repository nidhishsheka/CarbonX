"""A small reverse-mode automatic differentiation engine on NumPy, written so that every gradient can be checked.

Why not just import a deep-learning framework? Because the point of this phase is to understand what an LSTM, a GRU and an
attention block actually compute, and because a from-scratch engine can be verified exhaustively: every operation here is
tested against finite differences (tests/test_neural_autograd.py), and so is every model built from them. It is slow compared
with a real framework (Python overhead per operation) and is meant for the small series CarbonX has, not for big data.

Tensor holds `data` (ndarray) and, after backward(), `grad` (same shape). Each operation records its parents and a closure that
pushes the output's gradient to them. backward() walks the graph in reverse topological order.
"""
import numpy as np


def _unbroadcast(g, shape):
    """Sum a gradient back down to the shape an operand had before NumPy broadcast it."""
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for ax, n in enumerate(shape):
        if n == 1 and g.shape[ax] != 1:
            g = g.sum(axis=ax, keepdims=True)
    return g


class Tensor:
    __slots__ = ("data", "grad", "_parents", "_back", "requires_grad")

    def __init__(self, data, parents=(), back=None, requires_grad=False):
        self.data = np.asarray(data, dtype=float)
        self.grad = None
        self._parents = parents
        self._back = back
        self.requires_grad = requires_grad or any(p.requires_grad for p in parents)

    # ----------------------------------------------------------------------------- plumbing
    @property
    def shape(self):
        return self.data.shape

    def zero_grad(self):
        self.grad = None

    def _acc(self, g):
        self.grad = g.copy() if self.grad is None else self.grad + g

    def backward(self):
        if self.data.size != 1:
            raise ValueError("backward() needs a scalar output")
        order, seen = [], set()
        # iterative DFS: recurrent graphs are deep and Python's recursion limit is not
        stack = [(self, False)]
        while stack:
            t, done = stack.pop()
            if done:
                order.append(t)
                continue
            if id(t) in seen or not t.requires_grad:
                continue
            seen.add(id(t))
            stack.append((t, True))
            for p in t._parents:
                stack.append((p, False))
        self._acc(np.ones_like(self.data))
        for t in reversed(order):
            if t._back is not None and t.grad is not None:
                t._back(t.grad)

    # ------------------------------------------------------------------------------ operators
    def __add__(self, o):
        o = _t(o)
        out = Tensor(self.data + o.data, (self, o))
        def back(g):
            if self.requires_grad:
                self._acc(_unbroadcast(g, self.shape))
            if o.requires_grad:
                o._acc(_unbroadcast(g, o.shape))
        out._back = back
        return out
    __radd__ = __add__

    def __neg__(self):
        return self * -1.0

    def __sub__(self, o):
        return self + (-_t(o))

    def __rsub__(self, o):
        return _t(o) + (-self)

    def __mul__(self, o):
        o = _t(o)
        out = Tensor(self.data * o.data, (self, o))
        def back(g):
            if self.requires_grad:
                self._acc(_unbroadcast(g * o.data, self.shape))
            if o.requires_grad:
                o._acc(_unbroadcast(g * self.data, o.shape))
        out._back = back
        return out
    __rmul__ = __mul__

    def __truediv__(self, o):
        o = _t(o)
        return self * (o ** -1.0)

    def __pow__(self, p):
        out = Tensor(self.data ** p, (self,))
        out._back = lambda g: self._acc(g * p * self.data ** (p - 1))
        return out

    def matmul(self, o):
        o = _t(o)
        out = Tensor(self.data @ o.data, (self, o))
        def back(g):
            if self.requires_grad:
                self._acc(_unbroadcast(g @ np.swapaxes(o.data, -1, -2), self.shape))
            if o.requires_grad:
                o._acc(_unbroadcast(np.swapaxes(self.data, -1, -2) @ g, o.shape))
        out._back = back
        return out
    __matmul__ = matmul

    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,))
        def back(g):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self._acc(np.broadcast_to(g, self.shape))
        out._back = back
        return out

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    def __getitem__(self, idx):
        out = Tensor(self.data[idx], (self,))
        def back(g):
            full = np.zeros_like(self.data)
            np.add.at(full, idx, g)
            self._acc(full)
        out._back = back
        return out

    def reshape(self, *shape):
        out = Tensor(self.data.reshape(*shape), (self,))
        out._back = lambda g: self._acc(g.reshape(self.shape))
        return out

    def transpose(self, *axes):
        axes = axes or tuple(reversed(range(self.data.ndim)))
        out = Tensor(self.data.transpose(axes), (self,))
        inv = np.argsort(axes)
        out._back = lambda g: self._acc(g.transpose(inv))
        return out

    # ------------------------------------------------------------------------ nonlinearities
    def sigmoid(self):
        s = 1.0 / (1.0 + np.exp(-np.clip(self.data, -60, 60)))
        out = Tensor(s, (self,))
        out._back = lambda g: self._acc(g * s * (1 - s))
        return out

    def tanh(self):
        th = np.tanh(self.data)
        out = Tensor(th, (self,))
        out._back = lambda g: self._acc(g * (1 - th ** 2))
        return out

    def relu(self):
        out = Tensor(np.maximum(self.data, 0), (self,))
        out._back = lambda g: self._acc(g * (self.data > 0))
        return out

    def elu(self):
        d = self.data
        out = Tensor(np.where(d > 0, d, np.exp(np.minimum(d, 0)) - 1), (self,))
        out._back = lambda g: self._acc(g * np.where(d > 0, 1.0, np.exp(np.minimum(d, 0))))
        return out

    def exp(self):
        e = np.exp(np.clip(self.data, -60, 60))
        out = Tensor(e, (self,))
        out._back = lambda g: self._acc(g * e)
        return out

    def softmax(self, axis=-1):
        z = self.data - self.data.max(axis=axis, keepdims=True)
        e = np.exp(z)
        s = e / e.sum(axis=axis, keepdims=True)
        out = Tensor(s, (self,))
        out._back = lambda g: self._acc(s * (g - (g * s).sum(axis=axis, keepdims=True)))
        return out

    def abs(self):
        out = Tensor(np.abs(self.data), (self,))
        out._back = lambda g: self._acc(g * np.sign(self.data))
        return out

    def maximum(self, o):
        """Elementwise max with a constant or tensor (used by the pinball loss)."""
        o = _t(o)
        take = self.data >= o.data
        out = Tensor(np.where(take, self.data, o.data), (self, o))
        def back(g):
            if self.requires_grad:
                self._acc(_unbroadcast(g * take, self.shape))
            if o.requires_grad:
                o._acc(_unbroadcast(g * ~take, o.shape))
        out._back = back
        return out


def _t(x):
    return x if isinstance(x, Tensor) else Tensor(x)


def param(data):
    return Tensor(data, requires_grad=True)


def concat(ts, axis=-1):
    ts = [_t(t) for t in ts]
    out = Tensor(np.concatenate([t.data for t in ts], axis=axis), tuple(ts))
    sizes = [t.data.shape[axis] for t in ts]
    def back(g):
        parts = np.split(g, np.cumsum(sizes)[:-1], axis=axis)
        for t, p in zip(ts, parts):
            if t.requires_grad:
                t._acc(p)
    out._back = back
    return out


def stack(ts, axis=0):
    ts = [_t(t) for t in ts]
    out = Tensor(np.stack([t.data for t in ts], axis=axis), tuple(ts))
    def back(g):
        for i, t in enumerate(ts):
            if t.requires_grad:
                t._acc(np.take(g, i, axis=axis))
    out._back = back
    return out


def layer_norm(x, gain, bias, eps=1e-5):
    """Normalise over the last axis, then scale and shift. Composed from primitives so its gradient is checked for free."""
    mu = x.mean(axis=-1, keepdims=True)
    xc = x - mu
    var = (xc * xc).mean(axis=-1, keepdims=True)
    return xc * ((var + eps) ** -0.5) * gain + bias


def mse(pred, target):
    d = pred - _t(target)
    return (d * d).mean()


def pinball(pred, target, q):
    """Quantile loss. pred (N,) or (N,1); minimised by the q-th conditional quantile."""
    d = _t(target) - pred
    return (d * q).maximum(d * (q - 1.0)).mean()


# ---------------------------------------------------------------------------------------------- gradient checking
def numerical_grad(fn, p, eps=1e-6):
    """Central finite differences of the scalar fn() with respect to every entry of parameter p."""
    g = np.zeros_like(p.data)
    it = np.nditer(p.data, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = p.data[i]
        p.data[i] = old + eps
        up = float(fn().data)
        p.data[i] = old - eps
        down = float(fn().data)
        p.data[i] = old
        g[i] = (up - down) / (2 * eps)
    return g


def check_gradients(fn, params, eps=1e-6):
    """-> max relative error between backprop and finite differences over all params. fn() must rebuild the graph each call."""
    for p in params:
        p.zero_grad()
    fn().backward()
    worst = 0.0
    for p in params:
        a = p.grad if p.grad is not None else np.zeros_like(p.data)
        n = numerical_grad(fn, p, eps)
        denom = np.maximum(np.abs(a) + np.abs(n), 1e-5)         # floor: a true-zero gradient must not turn 1e-10 noise into "100% error"
        worst = max(worst, float(np.max(np.abs(a - n) / denom)))
    return worst
