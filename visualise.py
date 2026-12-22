"""Watch the network learn: decision boundary + loss curve. Complete."""
import matplotlib.pyplot as plt
import numpy as np


def plot_boundary(ax, model, X, y, title=""):
    x_min, x_max = X[:, 0].min() - 0.1, X[:, 0].max() + 0.1
    y_min, y_max = X[:, 1].min() - 0.1, X[:, 1].max() + 0.1
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200)
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    probs = model.forward(grid)[:, 1].reshape(xx.shape)
    ax.contourf(xx, yy, probs, levels=20, cmap="RdBu", alpha=0.6, vmin=0, vmax=1)
    ax.scatter(X[y == 0, 0], X[y == 0, 1], s=8, c="red", label="class 0")
    ax.scatter(X[y == 1, 0], X[y == 1, 1], s=8, c="blue", label="class 1")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)


def plot_training(snapshots, X, y, losses):
    fig, axes = plt.subplots(1, len(snapshots) + 1, figsize=(20, 4))
    for ax, (epoch, model) in zip(axes, snapshots):
        plot_boundary(ax, model, X, y, title=f"after {epoch} epochs")
    axes[-1].plot(losses)
    axes[-1].set_xlabel("epoch")
    axes[-1].set_ylabel("cross-entropy loss")
    axes[-1].set_title("loss curve")
    plt.tight_layout()
    plt.savefig("training.png", dpi=120)
    print("saved training.png")
