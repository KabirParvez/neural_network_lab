"""Stage 1 training run: spirals, from-scratch MLP, visualised."""
from nn.data import make_spirals, one_hot
from nn.network import MLP
from visualise import plot_training
import copy

def main():
    X, y = make_spirals(n_per_class=200, noise=0.15, seed=0)
    y_onehot = one_hot(y, 2)

    model = MLP(input_dim=2, hidden_dim=64, output_dim=2, seed=0)
    losses = []
    snapshots = []
    for epoch in range(3000):
        if epoch in (0, 200, 1000):
            snapshots.append((epoch, copy.deepcopy(model)))
        loss = model.train_epoch(X, y_onehot, lr=1.0)
        losses.append(loss)
        if epoch % 500 == 0 or epoch == 2999:
            print(f"epoch {epoch:4d}  loss {loss:.4f}  accuracy {model.accuracy(X, y):.3f}")
    snapshots.append((3000, model))

    print(f"final accuracy: {model.accuracy(X, y):.3f}")
    X_test, y_test = make_spirals(n_per_class=200, noise=0.15, seed=1)
    print(f"test accuracy: {model.accuracy(X_test, y_test):.3f}")
    plot_training(snapshots, X, y, losses)


if __name__ == "__main__":
    main()
