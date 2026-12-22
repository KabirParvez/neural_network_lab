import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from nn.activations import relu
from snake import Snake

ap = argparse.ArgumentParser()
ap.add_argument("--games", type=int, default=100, help="games for the score test")
ap.add_argument("--headless", action="store_true", help="skip the window")
ap.add_argument("--features", default="basic", choices=["basic", "far", "space"])
args = ap.parse_args()

p = np.load("snake_qnet.npz")


def choose(state):                                   # always the best move, never random
    q = relu(state @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]
    return int(q.argmax())


env = Snake(seed=123, features=args.features)
scores = []
for _ in range(args.games):
    state, done = env.reset(), False
    while not done:
        state, _, done = env.step(choose(state))
    scores.append(env.score)

print(f"{args.games} games, no exploring")
print(f"average apples: {np.mean(scores):.1f}   best: {max(scores)}   worst: {min(scores)}")
print(f"games with 0 apples: {sum(s == 0 for s in scores)}")

if not args.headless:
    cmap = ListedColormap(["#1e1e1e", "#3fa34d", "#a7e07a", "#e63946"])
    plt.ion()
    fig, ax = plt.subplots(figsize=(5, 5))
    img = ax.imshow(env.grid(), cmap=cmap, vmin=0, vmax=3)
    ax.axis("off")
    for game in range(5):
        state, done = env.reset(), False
        while not done:
            state, _, done = env.step(choose(state))
            img.set_data(env.grid())
            ax.set_title(f"watching game {game + 1}   apples {env.score}")
            plt.pause(0.08)
        plt.pause(0.8)
    plt.ioff()
    plt.show()