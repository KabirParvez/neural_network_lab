"""Activation functions and their derivatives. Complete — read, don't edit yet."""
import numpy as np


def relu(z):
    return np.maximum(0, z)


def relu_grad(z):
    return (z > 0).astype(float)


def softmax(z):
    """Numerically stable softmax over rows."""
    shifted = z - z.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def cross_entropy(probs, y_onehot):
    """Mean cross-entropy loss. probs: (N, C), y_onehot: (N, C)."""
    n = probs.shape[0]
    clipped = np.clip(probs, 1e-12, 1.0)
    return -np.sum(y_onehot * np.log(clipped)) / n
