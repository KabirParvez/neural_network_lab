# Neural Network Lab

Build a neural network **from scratch in NumPy** — forward propagation,
backpropagation, supervised, unsupervised and reinforcement learning —
with a visualiser so you can watch it learn.

No PyTorch, no TensorFlow. Every gradient is yours.

## Setup (Windows, uv)

```powershell
cd neural-network-lab
uv sync
uv run python train.py
```

## Stage 1 — Supervised (start here)

1. Open `nn/network.py`. Three methods are stubbed with TODOs:
   `forward`, `backward`, `step`. Hints are in the docstrings.
2. Run the gradient check — it proves your backprop maths is correct
   before you train anything:

```powershell
uv run pytest tests/ -v
```

3. Train on the spiral dataset and watch the decision boundary form:

```powershell
uv run python train.py
```

Success = loss falling, accuracy climbing past ~90% on spirals,
and a boundary plot that bends around the two arms.

## Roadmap

- **Stage 1 — Supervised:** MLP from scratch, spirals + MNIST, visualiser
- **Stage 2 — Unsupervised:** autoencoder, latent-space plot, k-means compare
- **Stage 3 — Reinforcement:** Q-learning gridworld, then DQN Snake
- **Stage 4 — PyTorch:** rebuild Stage 1 with autograd; now it is not magic

See `LESSONS.md` for what to learn at each step and the questions to
answer in your own words before moving on.
