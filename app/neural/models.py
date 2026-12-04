"""Sequence models built from the autograd engine: LSTM, GRU and a Temporal-Fusion-Transformer-style network ("TFT-lite").

All three read a window of the plant's last W months (one feature vector per month) plus covariates that are KNOWN for the month
being forecast (calendar, planned production, the plant's fixed traits) and output a forecast of next month's log emissions.

  LSTM / GRU   the classic gated recurrent cells, written out gate by gate (see the cell docstrings).
  TFT-lite     the ideas of Lim et al. (2021), simplified: per-feature variable selection (a learned softmax over inputs, which
               doubles as an importance readout), an LSTM encoder, gated skip connections with layer norm, one attention layer
               over the window (which months mattered), and quantile outputs (10/50/90%) so it yields an interval, not just a
               point. It is NOT the full published TFT (no static-covariate encoders, no multi-horizon decoder, single head).

Everything is checked against finite differences in tests/test_neural_models.py.
"""
import math

import numpy as np

from .autograd import Tensor, concat, layer_norm, param, stack

QUANTILES = (0.1, 0.5, 0.9)


def _glorot(rng, n_in, n_out):
    lim = math.sqrt(6.0 / (n_in + n_out))
    return param(rng.uniform(-lim, lim, size=(n_in, n_out)))


class Linear:
    def __init__(self, rng, n_in, n_out):
        self.W, self.b = _glorot(rng, n_in, n_out), param(np.zeros((1, n_out)))

    def __call__(self, x):
        return x @ self.W + self.b

    def params(self):
        return {"W": self.W, "b": self.b}


class LSTMCell:
    """i = s(Wi[x,h]), f = s(Wf[x,h]), g = tanh(Wg[x,h]), o = s(Wo[x,h]);  c' = f*c + i*g;  h' = o*tanh(c').
    The cell state c is a conveyor belt the gates can write to or erase from, which is what lets gradients survive long windows."""
    def __init__(self, rng, n_in, n_hidden):
        self.H = n_hidden
        self.W = _glorot(rng, n_in + n_hidden, 4 * n_hidden)
        b = np.zeros((1, 4 * n_hidden))
        b[:, n_hidden:2 * n_hidden] = 1.0                                  # start with the forget gate open
        self.b = param(b)

    def __call__(self, x, state):
        h, c = state
        z = concat([x, h], axis=-1) @ self.W + self.b
        H = self.H
        i, f, g, o = z[:, :H].sigmoid(), z[:, H:2 * H].sigmoid(), z[:, 2 * H:3 * H].tanh(), z[:, 3 * H:].sigmoid()
        c2 = f * c + i * g
        return o * c2.tanh(), c2

    def init_state(self, batch):
        return Tensor(np.zeros((batch, self.H))), Tensor(np.zeros((batch, self.H)))

    def params(self):
        return {"W": self.W, "b": self.b}


class GRUCell:
    """r = s(Wr[x,h]), z = s(Wz[x,h]), n = tanh(Wn[x, r*h]);  h' = (1-z)*n + z*h.  Two gates instead of three, no separate cell state."""
    def __init__(self, rng, n_in, n_hidden):
        self.H = n_hidden
        self.Wrz = _glorot(rng, n_in + n_hidden, 2 * n_hidden)
        self.brz = param(np.zeros((1, 2 * n_hidden)))
        self.Wn = _glorot(rng, n_in + n_hidden, n_hidden)
        self.bn = param(np.zeros((1, n_hidden)))

    def __call__(self, x, state):
        h = state
        H = self.H
        rz = (concat([x, h], axis=-1) @ self.Wrz + self.brz).sigmoid()
        r, z = rz[:, :H], rz[:, H:]
        n = (concat([x, r * h], axis=-1) @ self.Wn + self.bn).tanh()
        return (1.0 - z) * n + z * h

    def init_state(self, batch):
        return Tensor(np.zeros((batch, self.H)))

    def params(self):
        return {"Wrz": self.Wrz, "brz": self.brz, "Wn": self.Wn, "bn": self.bn}


class Recurrent:
    """window -> recurrent cell -> last hidden state ++ known covariates -> small dense head -> forecast."""
    def __init__(self, kind, n_features, n_known, hidden=16, rng=None, n_out=1):
        rng = rng or np.random.default_rng(0)
        self.kind, self.n_out = kind, n_out
        self.cell = (LSTMCell if kind == "lstm" else GRUCell)(rng, n_features, hidden)
        self.fc1 = Linear(rng, hidden + n_known, hidden)
        self.fc2 = Linear(rng, hidden, n_out)

    def forward(self, X, known):
        """X: (B, W, F) ndarray; known: (B, K) ndarray -> Tensor (B, n_out)."""
        B, W, _ = X.shape
        state = self.cell.init_state(B)
        for t in range(W):
            x = Tensor(X[:, t, :])
            state = self.cell(x, state)
        h = state[0] if self.kind == "lstm" else state
        z = self.fc1(concat([h, Tensor(known)], axis=-1)).elu()
        return self.fc2(z), {}

    def params(self):
        out = {f"cell.{k}": v for k, v in self.cell.params().items()}
        out.update({f"fc1.{k}": v for k, v in self.fc1.params().items()})
        out.update({f"fc2.{k}": v for k, v in self.fc2.params().items()})
        return out


class GRN:
    """Gated residual network: out = LayerNorm(skip(x) + GLU(W2 elu(W1 x))). A way to apply a nonlinearity that can switch itself off."""
    def __init__(self, rng, n_in, n_hidden, n_out):
        self.l1, self.l2 = Linear(rng, n_in, n_hidden), Linear(rng, n_hidden, 2 * n_out)
        self.skip = Linear(rng, n_in, n_out) if n_in != n_out else None
        self.gain, self.bias = param(np.ones((1, n_out))), param(np.zeros((1, n_out)))
        self.n_out = n_out

    def __call__(self, x):
        z = self.l2(self.l1(x).elu())
        glu = z[:, :self.n_out] * z[:, self.n_out:].sigmoid()
        skip = self.skip(x) if self.skip is not None else x
        return layer_norm(skip + glu, self.gain, self.bias)

    def params(self):
        out = {f"l1.{k}": v for k, v in self.l1.params().items()}
        out.update({f"l2.{k}": v for k, v in self.l2.params().items()})
        if self.skip is not None:
            out.update({f"skip.{k}": v for k, v in self.skip.params().items()})
        out.update({"gain": self.gain, "bias": self.bias})
        return out


class TFTLite:
    def __init__(self, n_features, n_known, hidden=16, rng=None, quantiles=QUANTILES):
        rng = rng or np.random.default_rng(0)
        d, F = hidden, n_features
        self.F, self.d, self.quantiles = F, d, tuple(quantiles)
        self.var_w = param(rng.normal(0, 0.5, size=(F, d)))                 # one tiny embedding per input variable
        self.var_b = param(np.zeros((F, d)))
        self.select = GRN(rng, F, d, F)                                      # decides, month by month, which variables to listen to
        self.lstm = LSTMCell(rng, d, d)
        self.glu = Linear(rng, d, 2 * d)
        self.g1, self.b1 = param(np.ones((1, d))), param(np.zeros((1, d)))
        self.wq, self.wk, self.wv = Linear(rng, d, d), Linear(rng, d, d), Linear(rng, d, d)
        self.glu2 = Linear(rng, d, 2 * d)
        self.g2, self.b2 = param(np.ones((1, d))), param(np.zeros((1, d)))
        self.out = GRN(rng, d + n_known, d, d)
        self.head = Linear(rng, d, len(self.quantiles))

    def forward(self, X, known):
        B, W, F = X.shape
        d = self.d
        enc, sel_all = [], []
        state = self.lstm.init_state(B)
        for t in range(W):
            x = Tensor(X[:, t, :])
            emb = x.reshape(B, F, 1) * self.var_w + self.var_b               # (B,F,d)
            w = self.select(x).softmax(axis=-1)                              # (B,F) variable-selection weights
            mixed = (emb * w.reshape(B, F, 1)).sum(axis=1)                   # (B,d)
            state = self.lstm(mixed, state)
            z = self.glu(state[0])
            gated = z[:, :d] * z[:, d:].sigmoid()
            enc.append(layer_norm(mixed + gated, self.g1, self.b1))
            sel_all.append(w.data)
        H = stack(enc, axis=1)                                               # (B,W,d)
        q = self.wq(enc[-1]).reshape(B, 1, d)                                # the last month asks: which earlier months matter?
        K = self.wk(H.reshape(B * W, d)).reshape(B, W, d)
        V = self.wv(H.reshape(B * W, d)).reshape(B, W, d)
        att = ((q @ K.transpose(0, 2, 1)) * (1.0 / math.sqrt(d))).softmax(axis=-1)      # (B,1,W)
        ctx = (att @ V).reshape(B, d)
        z = self.glu2(ctx)
        fused = layer_norm(enc[-1] + z[:, :d] * z[:, d:].sigmoid(), self.g2, self.b2)
        h = self.out(concat([fused, Tensor(known)], axis=-1))
        return self.head(h), {"attention": att.data.reshape(B, W), "selection": np.mean(sel_all, axis=0)}

    def params(self):
        out = {"var_w": self.var_w, "var_b": self.var_b, "g1": self.g1, "b1": self.b1, "g2": self.g2, "b2": self.b2}
        for name, mod in (("select", self.select), ("lstm", self.lstm), ("glu", self.glu), ("wq", self.wq), ("wk", self.wk),
                          ("wv", self.wv), ("glu2", self.glu2), ("out", self.out), ("head", self.head)):
            out.update({f"{name}.{k}": v for k, v in mod.params().items()})
        return out


def build(kind, n_features, n_known, hidden=16, seed=0):
    rng = np.random.default_rng(seed)
    if kind in ("lstm", "gru"):
        return Recurrent(kind, n_features, n_known, hidden, rng)
    if kind == "tft":
        return TFTLite(n_features, n_known, hidden, rng)
    raise ValueError(f"unknown model kind {kind!r}")
