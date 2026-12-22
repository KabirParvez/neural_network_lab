"""Toy datasets you can see. Complete."""
import numpy as np


def make_spirals(n_per_class=200, noise=0.15, seed=0):
    """Two interleaved spirals. A linear model cannot separate these —
    that is the point. Returns X (N,2), y (N,) with labels 0/1."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for cls in range(2):
        r = np.linspace(0.0, 1.0, n_per_class)
        theta = np.linspace(cls * np.pi, cls * np.pi + 3 * np.pi, n_per_class)
        theta = theta + rng.normal(0, noise, n_per_class)
        xs.append(np.c_[r * np.sin(theta), r * np.cos(theta)])
        ys.append(np.full(n_per_class, cls))
    X = np.vstack(xs)
    y = np.concatenate(ys)
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def one_hot(y, num_classes):
    out = np.zeros((len(y), num_classes))
    out[np.arange(len(y)), y] = 1.0
    return out
