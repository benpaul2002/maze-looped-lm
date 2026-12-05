import random
from collections import deque
import numpy as np
import torch

WALL, OPEN, START, GOAL = 0, 1, 2, 3
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def generate(n, extra=0.0, rng=random):
    H = 2 * n + 1
    g = np.zeros((H, H), dtype=np.int64)
    seen = np.zeros((n, n), bool)
    r, c = rng.randrange(n), rng.randrange(n)
    seen[r, c] = True
    g[2 * r + 1, 2 * c + 1] = OPEN
    stack = [(r, c)]
    while stack:
        r, c = stack[-1]
        nb = [(r + a, c + b) for a, b in DIRS if 0 <= r + a < n and 0 <= c + b < n and not seen[r + a, c + b]]
        if not nb:
            stack.pop()
            continue
        nr, nc = rng.choice(nb)
        seen[nr, nc] = True
        g[2 * nr + 1, 2 * nc + 1] = OPEN
        g[r + nr + 1, c + nc + 1] = OPEN
        stack.append((nr, nc))
    if extra > 0:
        walls = [(i, j) for i in range(1, H - 1) for j in range(1, H - 1) if (i + j) % 2 and g[i, j] == WALL]
        for p in rng.sample(walls, int(extra * len(walls))):
            g[p] = OPEN
    cells = [(2 * r + 1, 2 * c + 1) for r in range(n) for c in range(n)]
    s, t = rng.sample(cells, 2)
    g[s], g[t] = START, GOAL
    return g


def bfs(g, src):
    H, W = g.shape
    d = np.full((H, W), -1)
    d[src] = 0
    q = deque([src])
    while q:
        r, c = q.popleft()
        for a, b in DIRS:
            p = (r + a, c + b)
            if 0 <= p[0] < H and 0 <= p[1] < W and g[p] != WALL and d[p] < 0:
                d[p] = d[r, c] + 1
                q.append(p)
    return d


def find(g, v):
    return tuple(int(i) for i in np.argwhere(g == v)[0])


def target(g):
    s, t = find(g, START), find(g, GOAL)
    d = bfs(g, t)
    m = np.zeros_like(g)
    p = s
    m[p] = 1
    while p != t:
        p = next(q for q in ((p[0] + a, p[1] + b) for a, b in DIRS) if d[q] == d[p] - 1)
        m[p] = 1
    return m


def check(g, pred):
    pred = np.asarray(pred).astype(bool)
    s, t = find(g, START), find(g, GOAL)
    out = dict(valid=False, shortest=False, len=int(pred.sum()) - 1, best=int(bfs(g, s)[t]))
    if not (pred[s] and pred[t]) or (pred & (g == WALL)).any():
        return out
    P = np.pad(pred, 1).astype(int)
    for r, c in zip(*np.nonzero(pred)):
        k = P[r, c + 1] + P[r + 2, c + 1] + P[r + 1, c] + P[r + 1, c + 2]
        if k != (1 if (r, c) in (s, t) else 2):
            return out
    if (bfs(pred.astype(np.int64), s)[pred] < 0).any():
        return out
    out["valid"] = True
    out["shortest"] = out["len"] == out["best"]
    return out


def batch(n, B, extra=0.0, rng=random):
    gs = [generate(n, extra, rng) for _ in range(B)]
    return torch.tensor(np.stack(gs)), torch.tensor(np.stack([target(g) for g in gs]), dtype=torch.float32)


def show(g, pred=None):
    out = []
    for i in range(g.shape[0]):
        row = ""
        for j in range(g.shape[1]):
            ch = "# SG"[g[i, j]]
            if pred is not None and pred[i, j] and ch in "# ":
                ch = "X" if ch == "#" else "*"
            row += ch
        out.append(row)
    return "\n".join(out)


if __name__ == "__main__":
    rng = random.Random(0)
    for extra in (0, 0.3):
        g = generate(6, extra, rng)
        y = target(g)
        print(show(g, y))
        print(check(g, y))
