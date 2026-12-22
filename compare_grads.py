import numpy as np
import torch
from torch import nn

from nn.data import make_spirals, one_hot
from nn.network import MLP

X, y = make_spirals(n_per_class=20, noise=0.15, seed=0)

# your NumPy network
mine = MLP(input_dim=2, hidden_dim=8, output_dim=2, seed=0)
mine.loss(X, one_hot(y, 2))
mine.backward(one_hot(y, 2))

# a PyTorch network holding the same weights
net = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 2))
with torch.no_grad():
    net[0].weight.copy_(torch.tensor(mine.W1.T))     # PyTorch stores weights as (out, in)
    net[0].bias.copy_(torch.tensor(mine.b1))
    net[2].weight.copy_(torch.tensor(mine.W2.T))
    net[2].bias.copy_(torch.tensor(mine.b2))

loss = nn.CrossEntropyLoss()(net(torch.tensor(X, dtype=torch.float32)),
                             torch.tensor(y, dtype=torch.long))
loss.backward()

pairs = {
    "W1": (mine.grads["W1"], net[0].weight.grad.numpy().T),
    "b1": (mine.grads["b1"], net[0].bias.grad.numpy()),
    "W2": (mine.grads["W2"], net[2].weight.grad.numpy().T),
    "b2": (mine.grads["b2"], net[2].bias.grad.numpy()),
}
for name, (yours, theirs) in pairs.items():
    diff = np.abs(yours - theirs).max()
    print(f"{name}: biggest difference {diff:.2e}   match: {np.allclose(yours, theirs, atol=1e-5)}")