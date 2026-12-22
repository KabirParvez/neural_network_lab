import random

import numpy as np

DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]      # up, right, down, left


class Snake:
    def __init__(self, size=10, seed=None, features="basic"):
        self.size = size
        self.features = features
        self.rng = random.Random(seed)
        self.reset()

    def reset(self):
        mid = self.size // 2
        self.body = [(mid, mid), (mid, mid - 1), (mid, mid - 2)]   # head first
        self.dir = 1                                               # heading right
        self.score = 0
        self.since_food = 0
        self._place_food()
        return self.state()

    def _place_food(self):
        free = [(r, c) for r in range(self.size) for c in range(self.size)
                if (r, c) not in self.body]
        self.food = self.rng.choice(free) if free else None

    def _blocked(self, cell):
        r, c = cell
        outside = not (0 <= r < self.size and 0 <= c < self.size)
        return outside or cell in self.body[:-1]   # the tail moves away, so it is safe

    def state(self):
        head, d = self.body[0], self.dir
        ahead = [DIRS[d], DIRS[(d + 1) % 4], DIRS[(d - 1) % 4]]    # straight, right, left
        danger = [self._blocked((head[0] + dr, head[1] + dc)) for dr, dc in ahead]
        heading = [d == i for i in range(4)]
        fr, fc = self.food if self.food else head
        food = [fc < head[1], fc > head[1], fr < head[0], fr > head[0]]
        extra = []
        if self.features in ("far", "space"):                       # danger 2 squares ahead
            extra += [self._blocked((head[0] + 2 * dr, head[1] + 2 * dc)) for dr, dc in ahead]
        if self.features == "space":                                # room to move after each turn
            extra += [self._room((head[0] + dr, head[1] + dc)) for dr, dc in ahead]
        return np.array(danger + heading + food + extra, dtype=float)

    def _room(self, start):
        if self._blocked(start):
            return 0.0
        seen, todo = {start}, [start]
        while todo:
            r, c = todo.pop()
            for dr, dc in DIRS:
                n = (r + dr, c + dc)
                if n not in seen and not self._blocked(n):
                    seen.add(n)
                    todo.append(n)
        return len(seen) / (self.size * self.size)

    def step(self, action):                    # 0 straight, 1 turn right, 2 turn left
        self.dir = [self.dir, (self.dir + 1) % 4, (self.dir - 1) % 4][action]
        dr, dc = DIRS[self.dir]
        new = (self.body[0][0] + dr, self.body[0][1] + dc)
        self.since_food += 1
        if self._blocked(new) or self.since_food > 100:
            return self.state(), -10, True
        self.body.insert(0, new)
        if new == self.food:
            self.score += 1
            self.since_food = 0
            self._place_food()
            return self.state(), 10, self.food is None
        self.body.pop()
        return self.state(), 0, False

    def grid(self):
        g = np.zeros((self.size, self.size), dtype=int)
        for r, c in self.body[1:]:
            g[r, c] = 1
        g[self.body[0]] = 2
        if self.food:
            g[self.food] = 3
        return g