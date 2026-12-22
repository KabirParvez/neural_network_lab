import torch
from torch import nn

from nn.data import make_spirals

torch.manual_seed(0)

X, y = make_spirals(n_per_class=200, noise=0.15, seed=0)
X_test, y_test = make_spirals(n_per_class=200, noise=0.15, seed=1)
X, X_test = torch.tensor(X, dtype=torch.float32), torch.tensor(X_test, dtype=torch.float32)
y, y_test = torch.tensor(y, dtype=torch.long), torch.tensor(y_test, dtype=torch.long)

model = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 2))
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=1.0)

for epoch in range(3000):
    optimizer.zero_grad()
    loss = loss_fn(model(X), y)
    loss.backward()
    optimizer.step()
    if epoch % 500 == 0 or epoch == 2999:
        acc = (model(X).argmax(dim=1) == y).float().mean().item()
        print(f"epoch {epoch:4d}  loss {loss.item():.4f}  accuracy {acc:.3f}")

with torch.no_grad():
    test_acc = (model(X_test).argmax(dim=1) == y_test).float().mean().item()
print(f"test accuracy: {test_acc:.3f}")