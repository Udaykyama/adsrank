"""Logistic-regression ranker trained with SGD (no external libraries)."""
import math
import random


def _sig(z):
    return 1 / (1 + math.exp(-max(-30.0, min(30.0, z))))


class Ranker:
    def __init__(self, active):
        self.active = list(active)          # feature indices this model may use
        self.w = [0.0] * len(self.active)

    def score(self, f):
        return sum(w * f[i] for w, i in zip(self.w, self.active))

    def fit(self, X, y, epochs=8, lr=0.3, l2=1e-4, seed=0):
        rng = random.Random(seed)
        idx = list(range(len(X)))
        for ep in range(epochs):
            rng.shuffle(idx)
            step = lr / (1 + ep)
            for n in idx:
                f = X[n]
                err = _sig(self.score(f)) - y[n]
                for k, i in enumerate(self.active):
                    self.w[k] -= step * (err * f[i] + l2 * self.w[k])
        return self
