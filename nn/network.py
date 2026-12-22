"""A multi-layer perceptron from scratch.

YOUR JOB: fill in forward(), backward() and step().
Everything else (init, predict, accuracy) is done for you.

Shapes to keep in your head (N = batch size):
    X        (N, input_dim)
    W1       (input_dim, hidden_dim)     b1 (hidden_dim,)
    Z1 = X @ W1 + b1                     (N, hidden_dim)
    A1 = relu(Z1)                        (N, hidden_dim)
    W2       (hidden_dim, output_dim)    b2 (output_dim,)
    Z2 = A1 @ W2 + b2                    (N, output_dim)
    P  = softmax(Z2)                     (N, output_dim)  class probabilities
"""
import numpy as np

from .activations import cross_entropy, relu, relu_grad, softmax


class MLP:
    def __init__(self, input_dim=2, hidden_dim=32, output_dim=2, seed=0):
        rng = np.random.default_rng(seed)
        # He initialisation: keeps signal scale stable through ReLU layers.
        self.W1 = rng.normal(0, np.sqrt(2 / input_dim), (input_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.W2 = rng.normal(0, np.sqrt(2 / hidden_dim), (hidden_dim, output_dim))
        self.b2 = np.zeros(output_dim)
        self.cache = {}
        self.grads = {}

    def forward(self, X):
        """TODO 1 — forward propagation.

        Compute Z1, A1, Z2, P using the shapes above.
        Cache X, Z1, A1, P in self.cache (backward needs them).
        Return P.
        """
        Z1 = X @ self.W1 + self.b1
        A1 = relu(Z1)
        Z2 = A1 @ self.W2 + self.b2
        P = softmax(Z2)
        self.cache = {"X": X, "Z1": Z1, "A1": A1, "P": P}
        return P

    def loss(self, X, y_onehot):
        probs = self.forward(X)
        return cross_entropy(probs, y_onehot)

    def backward(self, y_onehot):
        """TODO 2 — backpropagation. The heart of the project.

        With softmax + cross-entropy, the gradient at Z2 is beautifully
        simple:  dZ2 = (P - y_onehot) / N

        Then work backwards (N = batch size):
            dW2 = A1.T @ dZ2          db2 = dZ2.sum(axis=0)
            dA1 = dZ2 @ W2.T
            dZ1 = dA1 * relu_grad(Z1)
            dW1 = X.T @ dZ1           db1 = dZ1.sum(axis=0)

        Store all four in self.grads with keys "W1", "b1", "W2", "b2".
        Run the gradient check test to prove you got it right.
        """
        X, Z1, A1, P = (self.cache[k] for k in ("X", "Z1", "A1", "P"))
        N = X.shape[0]

        # output layer
        dZ2 = (P - y_onehot) / N
        dW2 = A1.T @ dZ2
        db2 = dZ2.sum(axis=0)

        # hidden layer
        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * relu_grad(Z1)
        dW1 = X.T @ dZ1
        db1 = dZ1.sum(axis=0)

        self.grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def step(self, lr):
        """TODO 3 — gradient descent update.

        Every parameter moves opposite its gradient:
            W1 -= lr * dW1   (and the same for b1, W2, b2)
        """
        self.W1 -= lr * self.grads["W1"]
        self.b1 -= lr * self.grads["b1"]
        self.W2 -= lr * self.grads["W2"]
        self.b2 -= lr * self.grads["b2"]

    def train_epoch(self, X, y_onehot, lr=0.1):
        loss = self.loss(X, y_onehot)
        self.backward(y_onehot)
        self.step(lr)
        return loss

    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)

    def accuracy(self, X, y):
        return float(np.mean(self.predict(X) == y))
