import matplotlib.pyplot as plt
import numpy as np

from nn.activations import relu, relu_grad


def init(sizes, seed=0):
    rng = np.random.default_rng(seed)
    W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
    b = [np.zeros(n) for n in sizes[1:]]
    return W, b


def forward(X, W, b):
    h1 = relu(X @ W[0] + b[0])            # encoder
    code = h1 @ W[1] + b[1]               # bottleneck: 2 numbers
    h2 = relu(code @ W[2] + b[2])         # decoder
    out = 1 / (1 + np.exp(-(h2 @ W[3] + b[3])))  # pixels between 0 and 1
    return [X, h1, code, h2, out]


def backward(A, W):
    X, h1, code, h2, out = A
    d = 2 * (out - X) / X.size * out * (1 - out)
    gW, gb = [None] * 4, [None] * 4
    for i in (3, 2, 1, 0):
        gW[i], gb[i] = A[i].T @ d, d.sum(axis=0)
        if i > 0:
            d = d @ W[i].T
            if i in (3, 1):               # layers that came out of ReLU
                d = d * relu_grad(A[i])
    return gW, gb


def train(X, epochs=10, batch=128, lr=0.001):
    W, b = init([784, 128, 16, 128, 784])
    params = W + b
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    rng = np.random.default_rng(0)
    t = 0
    for epoch in range(epochs):
        order = rng.permutation(len(X))
        total = 0
        for start in range(0, len(X), batch):
            x = X[order[start:start + batch]]
            A = forward(x, W, b)
            total += np.mean((A[-1] - x) ** 2) * len(x)
            gW, gb = backward(A, W)
            t += 1
            for p, g, mi, vi in zip(params, gW + gb, m, v):   # Adam update
                mi[:] = 0.9 * mi + 0.1 * g
                vi[:] = 0.999 * vi + 0.001 * g ** 2
                p -= lr * (mi / (1 - 0.9 ** t)) / (np.sqrt(vi / (1 - 0.999 ** t)) + 1e-8)
        print(f"epoch {epoch + 1:2d}  loss {total / len(X):.4f}")
    return W, b


def main():
    images = np.load("mnist.npz")["x_train"]
    X = images.reshape(len(images), 784) / 255.0
    W, b = train(X)

    out = forward(X[:10], W, b)[-1]
    fig, axes = plt.subplots(2, 10, figsize=(15, 3))
    for i in range(10):
        for row, img in enumerate((X[i], out[i])):
            axes[row, i].imshow(img.reshape(28, 28), cmap="gray")
            axes[row, i].axis("off")
    plt.savefig("reconstructions.png")
    np.savez("autoencoder.npz", *W, *b)
    print("saved reconstructions.png")


if __name__ == "__main__":
    main()