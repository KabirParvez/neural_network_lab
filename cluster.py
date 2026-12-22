import numpy as np

from autoencoder import forward


def kmeans(X, k=10, iters=50, seed=0):
    rng = np.random.default_rng(seed)
    centres = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        dist = ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        labels = dist.argmin(axis=1)              # nearest centre for each point
        for j in range(k):
            if (labels == j).any():
                centres[j] = X[labels == j].mean(axis=0)
    return labels


def purity(labels, y):
    correct = 0
    for j in np.unique(labels):
        correct += np.bincount(y[labels == j]).max()   # most common digit in this group
    return correct / len(y)


data = np.load("mnist.npz")
X = data["x_train"].reshape(-1, 784)[:5000] / 255.0
y = data["y_train"][:5000]

f = np.load("autoencoder.npz")
W = [f[f"arr_{i}"] for i in range(4)]
b = [f[f"arr_{i}"] for i in range(4, 8)]
code = forward(X, W, b)[2]

print(f"random guessing:         {np.bincount(y).max() / len(y):.3f}  (always say the most common digit)")
print(f"k-means on 2 AE numbers: {purity(kmeans(code), y):.3f}")
print(f"k-means on 784 pixels:   {purity(kmeans(X), y):.3f}")