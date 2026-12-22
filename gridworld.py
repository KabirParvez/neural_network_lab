import numpy as np

SIZE = 5
GOAL = (4, 4)
PITS = {(1, 1), (2, 3), (3, 1)}
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]      # up, down, left, right
NAMES = ["up", "down", "left", "right"]


def step(pos, action):
    r, c = pos[0] + MOVES[action][0], pos[1] + MOVES[action][1]
    if not (0 <= r < SIZE and 0 <= c < SIZE):
        return pos, -1, False                   # bumped a wall, stay put
    if (r, c) in PITS:
        return (r, c), -10, True                # fell in a pit
    if (r, c) == GOAL:
        return (r, c), 10, True                 # reached the goal
    return (r, c), -1, False                    # ordinary move costs 1


def train(episodes=500, alpha=0.5, gamma=0.9, epsilon=0.1, seed=0):
    rng = np.random.default_rng(seed)
    Q = np.zeros((SIZE, SIZE, 4))               # one score per action, per square
    for _ in range(episodes):
        pos, done = (0, 0), False
        while not done:
            if rng.random() < epsilon:
                a = int(rng.integers(4))        # explore
            else:
                a = int(Q[pos].argmax())        # exploit
            new, reward, done = step(pos, a)
            target = reward + (0 if done else gamma * Q[new].max())
            Q[pos][a] += alpha * (target - Q[pos][a])
            pos = new
    return Q


def show_policy(Q):
    arrows = "^v<>"
    for r in range(SIZE):
        row = ""
        for c in range(SIZE):
            if (r, c) == GOAL:
                row += " G"
            elif (r, c) in PITS:
                row += " X"
            else:
                row += " " + arrows[int(Q[r, c].argmax())]
        print(row)


def follow(Q):
    pos, path = (0, 0), [(0, 0)]
    for _ in range(20):
        pos, _, done = step(pos, int(Q[pos].argmax()))
        path.append(pos)
        if done:
            break
    return path


if __name__ == "__main__":
    Q = train()
    show_policy(Q)
    path = follow(Q)
    print("path:", path)
    print("reached goal:", path[-1] == GOAL, " steps:", len(path) - 1)