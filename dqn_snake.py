import argparse
import copy
import random
from collections import deque

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from nn.activations import relu, relu_grad
from snake import Snake


class QNet:
    """11 numbers in -> 64 hidden -> 3 scores out (one per action)."""

    def __init__(self, n_in=11, seed=0):
        rng = np.random.default_rng(seed)
        self.p = {"W1": rng.normal(0, np.sqrt(2 / n_in), (n_in, 64)), "b1": np.zeros(64),
                  "W2": rng.normal(0, np.sqrt(2 / 64), (64, 3)), "b2": np.zeros(3)}
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def forward(self, X):
        Z1 = X @ self.p["W1"] + self.p["b1"]
        A1 = relu(Z1)
        return A1 @ self.p["W2"] + self.p["b2"], (X, Z1, A1)

    def train(self, X, actions, targets, lr=0.001):
        q, (X, Z1, A1) = self.forward(X)
        n = np.arange(len(X))
        dq = np.zeros_like(q)
        dq[n, actions] = 2 * (q[n, actions] - targets) / len(X)   # only the action taken
        dA1 = dq @ self.p["W2"].T
        dZ1 = dA1 * relu_grad(Z1)
        g = {"W2": A1.T @ dq, "b2": dq.sum(0), "W1": X.T @ dZ1, "b1": dZ1.sum(0)}
        self.t += 1
        for k in self.p:                                          # Adam
            self.m[k] = 0.9 * self.m[k] + 0.1 * g[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * g[k] ** 2
            mh = self.m[k] / (1 - 0.9 ** self.t)
            vh = self.v[k] / (1 - 0.999 ** self.t)
            self.p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--show-every", type=int, default=1, help="draw every Nth episode")
    ap.add_argument("--headless", action="store_true", help="no window, just print")
    ap.add_argument("--features", default="basic", choices=["basic", "far", "space"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    env = Snake(seed=args.seed, features=args.features)
    net = QNet(n_in=len(env.state()), seed=args.seed)
    target = copy.deepcopy(net)                  # frozen copy used to compute targets
    memory = deque(maxlen=20000)                 # replay buffer
    gamma, batch, sync_every = 0.9, 64, 300
    scores, record, total_steps = [], 0, 0
    random.seed(0)

    if not args.headless:
        plt.ion()
        fig, (ax_b, ax_s) = plt.subplots(1, 2, figsize=(11, 5))
        cmap = ListedColormap(["#1e1e1e", "#3fa34d", "#a7e07a", "#e63946"])
        img = ax_b.imshow(env.grid(), cmap=cmap, vmin=0, vmax=3)
        ax_b.axis("off")
        line, = ax_s.plot([], [], alpha=0.4, label="score")
        avg_line, = ax_s.plot([], [], label="average of last 20")
        ax_s.set_xlabel("episode")
        ax_s.set_ylabel("apples eaten")
        ax_s.legend(loc="upper left")

    for ep in range(args.episodes):
        eps = max(0.02, 1 - ep / (args.episodes * 0.5))   # explore less over time
        state, done = env.reset(), False
        draw = (not args.headless) and ep % args.show_every == 0
        while not done:
            if random.random() < eps:
                a = random.randrange(3)
            else:
                a = int(net.forward(state[None])[0][0].argmax())
            nxt, reward, done = env.step(a)
            memory.append((state, a, reward, nxt, done))
            state = nxt
            total_steps += 1

            if len(memory) >= batch:
                s, acts, r, s2, d = map(np.array, zip(*random.sample(memory, batch)))
                best_next = target.forward(s2)[0].max(axis=1)
                net.train(s, acts, r + gamma * best_next * (1 - d))
            if total_steps % sync_every == 0:
                target = copy.deepcopy(net)

            if draw:
                img.set_data(env.grid())
                ax_b.set_title(f"episode {ep + 1}   apples {env.score}   "
                               f"explore {eps:.0%}   record {max(record, env.score)}")
                plt.pause(0.001)

        scores.append(env.score)
        record = max(record, env.score)
        avg = np.mean(scores[-20:])
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"episode {ep + 1:4d}  apples {env.score:2d}  avg20 {avg:5.2f}  "
                  f"record {record:2d}  explore {eps:.2f}")
        if not args.headless:
            line.set_data(range(1, len(scores) + 1), scores)
            avg_line.set_data(range(1, len(scores) + 1),
                              [np.mean(scores[max(0, i - 19):i + 1]) for i in range(len(scores))])
            ax_s.relim()
            ax_s.autoscale_view()
            plt.pause(0.001)

    np.savez("snake_qnet.npz", **net.p)
    print("saved snake_qnet.npz")
    if not args.headless:
        plt.ioff()
        plt.show()


if __name__ == "__main__":
    main()