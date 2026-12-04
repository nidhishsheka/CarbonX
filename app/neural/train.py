"""Training: Adam, gradient clipping, mini-batches, early stopping on a chronologically LATER validation block.

Early stopping needs a validation set, and for a time series it must come after the training data, never be shuffled into it;
otherwise the stopping rule peeks at the future. The test block (backtest.py) is never seen here at all.
"""
import numpy as np

from .autograd import mse, pinball
from .models import QUANTILES


class Adam:
    def __init__(self, params, lr=3e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.params, self.lr, self.b1, self.b2, self.eps, self.wd = params, lr, betas[0], betas[1], eps, weight_decay
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]
        self.t = 0

    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad + self.wd * p.data
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p.data -= self.lr * mh / (np.sqrt(vh) + self.eps)


def clip_global_norm(params, max_norm):
    total = float(np.sqrt(sum(float((p.grad ** 2).sum()) for p in params if p.grad is not None)))
    if total > max_norm > 0:
        for p in params:
            if p.grad is not None:
                p.grad *= max_norm / total
    return total


def loss_fn(model, out, y):
    """MSE for point models; the sum of pinball losses over the quantiles for TFT-lite."""
    if out.shape[1] == 1:
        return mse(out, y)
    total = None
    for j, q in enumerate(QUANTILES):
        l = pinball(out[:, j:j + 1], y, q)
        total = l if total is None else total + l
    return total


def predict(model, X, known, batch=512):
    outs, aux = [], []
    for i in range(0, len(X), batch):
        o, a = model.forward(X[i:i + batch], known[i:i + batch])
        outs.append(o.data)
        aux.append(a)
    return np.concatenate(outs, axis=0), aux


def evaluate_loss(model, X, known, y, batch=512):
    from .autograd import Tensor
    total, n = 0.0, 0
    for i in range(0, len(X), batch):
        o, _ = model.forward(X[i:i + batch], known[i:i + batch])
        total += float(loss_fn(model, o, y[i:i + batch]).data) * len(o.data)
        n += len(o.data)
    return total / max(n, 1)


def fit(model, train, val, epochs=40, batch=64, lr=3e-3, weight_decay=1e-4, patience=6, clip=1.0, seed=0, verbose=False):
    """train/val are (X, known, y) tuples. Restores the weights from the best validation epoch.
    -> history dict(train, val, best_epoch, stopped_epoch)."""
    Xtr, Ktr, ytr = train
    Xva, Kva, yva = val
    if len(Xtr) == 0 or len(Xva) == 0:
        raise ValueError("training and validation sets must both be non-empty")
    params = list(model.params().values())
    opt = Adam(params, lr=lr, weight_decay=weight_decay)
    rng = np.random.default_rng(seed)
    best, best_state, best_epoch, bad = np.inf, None, 0, 0
    hist = {"train": [], "val": []}
    for ep in range(epochs):
        order = rng.permutation(len(Xtr))
        run, cnt = 0.0, 0
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            for p in params:
                p.zero_grad()
            out, _ = model.forward(Xtr[idx], Ktr[idx])
            loss = loss_fn(model, out, ytr[idx])
            loss.backward()
            clip_global_norm(params, clip)
            opt.step()
            run += float(loss.data) * len(idx)
            cnt += len(idx)
        v = evaluate_loss(model, Xva, Kva, yva)
        hist["train"].append(run / cnt)
        hist["val"].append(v)
        if verbose:
            print(f"  epoch {ep + 1:3d} train {run / cnt:.4f} val {v:.4f}")
        if v < best - 1e-6:
            best, best_epoch, bad = v, ep, 0
            best_state = [p.data.copy() for p in params]
        else:
            bad += 1
            if bad >= patience:
                break
    for p, s in zip(params, best_state):
        p.data[...] = s
    hist.update(best_epoch=best_epoch, stopped_epoch=len(hist["val"]) - 1, best_val=best)
    return hist
