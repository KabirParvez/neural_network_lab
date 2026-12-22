"""Gradient check: numerical vs analytic gradients.

If this passes, your backprop is mathematically correct.
Run: uv run pytest tests/ -v
"""
import numpy as np

from nn.data import make_spirals, one_hot
from nn.network import MLP


def test_forward_shapes():
    model = MLP(input_dim=2, hidden_dim=8, output_dim=2, seed=1)
    X, _ = make_spirals(n_per_class=10, seed=1)
    probs = model.forward(X)
    assert probs.shape == (20, 2)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-9)


def test_gradient_check():
    rng = np.random.default_rng(2)
    model = MLP(input_dim=2, hidden_dim=5, output_dim=2, seed=2)
    X = rng.normal(size=(6, 2))
    y = one_hot(np.array([0, 1, 1, 0, 1, 0]), 2)

    model.loss(X, y)
    model.backward(y)

    eps = 1e-5
    for name in ["W1", "b1", "W2", "b2"]:
        param = getattr(model, name)
        analytic = model.grads[name]
        numeric = np.zeros_like(param)
        it = np.nditer(param, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            old = param[idx]
            param[idx] = old + eps
            loss_plus = model.loss(X, y)
            param[idx] = old - eps
            loss_minus = model.loss(X, y)
            param[idx] = old
            numeric[idx] = (loss_plus - loss_minus) / (2 * eps)
            it.iternext()
        rel = np.linalg.norm(analytic - numeric) / (
            np.linalg.norm(analytic) + np.linalg.norm(numeric) + 1e-12
        )
        assert rel < 1e-6, f"{name}: relative gradient error {rel:.2e}"
