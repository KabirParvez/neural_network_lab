# Neural Network Lab: from scratch in NumPy

A small neural-network toolkit written in plain NumPy, with no deep-learning framework. It covers three kinds of learning:

1. **Supervised:** a two-layer network learns to separate two interleaved spirals.
2. **Unsupervised:** an autoencoder compresses handwritten digits, and the result is tested with k-means clustering.
3. **Reinforcement:** an agent learns a gridworld with tabular Q-learning, then plays Snake with a DQN.

Finally, the Stage 1 network is rebuilt in PyTorch, and its automatic gradients are compared against the hand-written ones.

Forward passes, backpropagation, the SGD and Adam updates, k-means, Q-learning and the DQN training loop are all written by hand. The only dependencies are NumPy and Matplotlib.

## Results

| Stage | Task | Result |
|---|---|---|
| 1 | Two spirals, 400 training dots | **99.8%** accuracy on training dots and on 400 unseen dots |
| 2 | Autoencoder, 2-number bottleneck | reconstruction loss 0.0444, k-means purity 0.503 |
| 2 | Autoencoder, 16-number bottleneck | reconstruction loss 0.0153, k-means purity 0.555 |
| 2 | k-means on raw pixels (baseline) | purity 0.571; always guessing the most common digit scores 0.113 |
| 3 | 5x5 gridworld, Q-learning | learns the shortest route (8 steps) and avoids all 3 pits |
| 3 | Snake, 11 basic inputs | 18.3 apples per game (mean of 3 seeds) |
| 3 | Snake, 17 inputs with "room to move" | **31.4 apples per game** (mean of 3 seeds) |
| 4 | Same spiral network in PyTorch | **99.8%** on training and unseen dots (final loss 0.0315) |
| 4 | Hand-written gradients vs PyTorch autograd | all four gradient arrays match, largest difference 1.4e-08 |

Notes on how these were measured:

- **Spirals:** train and test dots come from the same two spirals with different random noise. This shows the network learned the shape, not that it works on arbitrary data.
- **Autoencoder:** purity is measured on the first 5,000 training images with k-means (10 clusters, one run). Purity counts, in each cluster, how many images match that cluster's most common digit. Labels are used only for scoring, never for training.
- **Snake:** each score is the average over 100 games with no exploring and no learning, using a fixed evaluation seed. The three seeds are three separate trainings of 300 episodes.

### Snake: what the agent can see matters

| Inputs | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| 11 basic (danger ahead/left/right, heading, food direction) | 19.0 | 17.6 | 18.3 | 18.3 |
| + danger two squares ahead | 18.8 | 18.1 | 19.6 | 18.8 |
| + danger two ahead + room to move | 29.9 | 32.4 | 31.7 | 31.4 |

Danger two squares ahead made no clear difference (within seed-to-seed noise). Adding **room to move**, the fraction of the board still reachable after each possible turn (a flood fill), improved the score by about 13 apples. The snake was mostly dying by trapping itself, and the extra inputs let it see that coming.

## Pictures

| | |
|---|---|
| ![Spiral training](training.png) | Decision boundary after 0, 200, 1000 and 3000 epochs, with the loss curve |
| ![Digits](digits.png) | First ten MNIST training digits |
| ![Reconstructions](reconstructions.png) | Originals (top) and autoencoder redraws (bottom), 16-number bottleneck |
| ![Latent space](latent.png) | Each dot is one digit squeezed to 2 numbers (the 2-number version), coloured by true digit |

## Run it

Requires [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run pytest tests/ -v          # shape test and a numerical gradient check
uv run python train.py           # Stage 1: spirals, saves training.png
```

Stage 2 (downloads MNIST to `mnist.npz` on first run):

```
uv run python show_digits.py
uv run python autoencoder.py     # trains, saves reconstructions.png and autoencoder.npz
uv run python latent_plot.py     # plots the first two code numbers
uv run python cluster.py         # k-means purity comparison
```

The bottleneck size is the middle number in `init([784, 128, 16, 128, 784])` inside `train()` in `autoencoder.py`. Change `16` to `2` to reproduce the 2-number results.

Stage 3:

```
uv run python gridworld.py                              # prints the learned arrow map
uv run python dqn_snake.py --features space             # trains with a live window
uv run python dqn_snake.py --features space --show-every 10   # faster, draws every 10th episode
uv run python play_snake.py --features space            # 100-game score test, then watch 5 games
```

Options: `--features` is `basic`, `far` or `space`; `--seed` sets the random seed; `--headless` skips the window. Seeds are fixed, so the same command gives the same numbers on any machine.

Stage 4 (PyTorch is a large download, only needed here):

```
uv run python train_torch.py
uv run python compare_grads.py   # copies the NumPy weights into PyTorch and compares gradients
```

## Project layout

```
nn/activations.py    ReLU, its gradient, softmax
nn/data.py           spiral data and one-hot labels
nn/network.py        MLP: forward, backward, SGD step
tests/               shape test and numerical gradient check
train.py             Stage 1 training and plots
visualise.py         decision-boundary and loss plots
show_digits.py       MNIST loader
autoencoder.py       Stage 2 autoencoder (Adam, mini-batches)
latent_plot.py       2-D map of the codes
cluster.py           k-means and purity
gridworld.py         Stage 3 tabular Q-learning
snake.py             Snake game and input features
dqn_snake.py         DQN with replay buffer, target network, live view
play_snake.py        greedy evaluation and playback
train_torch.py       Stage 4: the spiral network in PyTorch
compare_grads.py     checks the hand-written gradients against autograd
```

## How the DQN works

- **State:** yes/no facts about the board (danger, heading, food direction), plus, in `space` mode, danger two squares ahead and the reachable-room fraction for each move.
- **Actions:** go straight, turn right, turn left.
- **Reward:** +10 for an apple, -10 for dying, 0 otherwise.
- **Q-network:** inputs, 64 ReLU units, 3 outputs (one score per action).
- **Replay buffer:** 20,000 past moves, sampled in batches of 64 so that learning is not dominated by consecutive, similar moves.
- **Target network:** a frozen copy of the network, refreshed every 300 steps, used to compute training targets so they don't shift on every update.
- **Exploration:** random moves start at 100% and fall to 2% over the first half of training.

## Limitations

- Results are from single trainings per setting (three seeds for Snake only), so small gaps should not be over-read.
- Stage 1's data is simple and low-noise, so 99.8% says little about harder problems.
- The autoencoder did not beat clustering on raw pixels: it was trained to reconstruct images, not to separate digits.
- The DQN code has no unit tests, only the end-to-end scores above. Snake agents here are far from perfect on a 10x10 board.
- The gradient comparison is a spot check on one small batch (40 dots, 8 hidden units), alongside the numerical gradient test, not a proof.

## Credits

Started from a lab scaffold with the network's forward, backward and step functions left to implement. The autoencoder, k-means, gridworld, Snake, DQN and evaluation code were added on top of it.