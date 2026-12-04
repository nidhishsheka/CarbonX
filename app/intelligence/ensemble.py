"""Stacked ensemble: learn how much to trust each model, on data none of them was fitted to.

1. Hold out a validation slice. By TIME for monitoring existing plants (the most recent months), or by PLANTS for predicting
   establishments the models have never seen. The slice must match the question being asked, otherwise the weights reward
   the wrong skill (in this project trees win on known plants and lose badly on unseen ones).
2. Fit every base model on the rest; predict the held-out slice.
3. Solve for non-negative weights minimising squared error in log space (NNLS), then normalise to sum to one.
4. Refit every base model on ALL the data; the ensemble prediction is the weighted blend.
Weights are exposed (`weights_`), so the ensemble can say which models it leaned on.
"""
import numpy as np
from scipy.optimize import nnls


class StackedEnsemble:
    name = "ensemble"

    def __init__(self, make_base, val="time", val_months=6, val_plant_share=0.25, seed=0):
        """make_base: zero-argument callable returning a FRESH dict name -> model."""
        self.make_base, self.val, self.val_months, self.val_plant_share, self.seed = make_base, val, val_months, val_plant_share, seed

    def _split(self, df):
        if self.val == "plants":
            plants = np.sort(df.est_id.unique())
            held = np.random.default_rng(self.seed).choice(plants, size=max(1, int(len(plants) * self.val_plant_share)), replace=False)
            mask = df.est_id.isin(held).values
            return df[~mask], df[mask]
        cut = df.t.max() - self.val_months + 1
        return df[df.t < cut], df[df.t >= cut]

    def fit(self, df):
        inner, val = self._split(df)
        base = self.make_base()
        self.names_ = list(base)
        P = np.column_stack([m.fit(inner).predict(val) for m in base.values()])
        w, _ = nnls(P, val["y"].values)
        self.weights_ = dict(zip(self.names_, (w / w.sum() if w.sum() > 0 else np.full(len(w), 1 / len(w)))))
        self.models_ = {n: m.fit(df) for n, m in self.make_base().items()}                 # refit on everything
        return self

    def predict(self, df):
        return sum(self.weights_[n] * self.models_[n].predict(df) for n in self.names_)

    def predict_members(self, df):
        return {n: m.predict(df) for n, m in self.models_.items()}


class MeanEnsemble:
    name = "mean_ensemble"

    def __init__(self, make_base):
        self.make_base = make_base

    def fit(self, df):
        self.models_ = {n: m.fit(df) for n, m in self.make_base().items()}
        return self

    def predict(self, df):
        return np.mean([m.predict(df) for m in self.models_.values()], axis=0)
