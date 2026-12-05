import math, random
import torch
import maze
from model import Looped

WALL, OPEN, START, GOAL, R, C, RR = range(7)
G, T = 8, 13
P = [9, 10, 11, 12]
TP = [14, 15, 16, 17]
GD = [20, 21, 22, 23]
RD = [24, 25, 26, 27]
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
OPP = [1, 0, 3, 2]

BETA = 5.0
K = 2.5


def make(fresh_pos=False, fresh_in=False):
    m = Looped(fresh_pos=fresh_pos, fresh_in=fresh_in)
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
        if not fresh_in:
            for i in range(4):
                m.embed.weight[i, i] = 1
        if not fresh_pos:
            for i in range(4, 7):
                m.embed.weight[i, i] = 1
        m.embed.weight[G, GOAL] = 1
        m.embed.weight[T, START] = 1

        a = math.sqrt(4 * BETA * 64 ** 2)
        qp, kp = (m.q_pos, m.k_pos) if fresh_pos else (m.q, m.k)
        ri, ci, rri = (0, 1, 2) if fresh_pos else (R, C, RR)
        for h, (dr, dc) in enumerate(DIRS):
            o = 16 * h
            qp.weight[o, ri] = 2 * a
            m.q.bias[o] = 2 * a * dr / 64
            qp.weight[o + 1, ci] = 2 * a
            m.q.bias[o + 1] = 2 * a * dc / 64
            m.q.bias[o + 2] = -a
            kp.weight[o, ri] = a
            kp.weight[o + 1, ci] = a
            kp.weight[o + 2, rri] = a
            m.v.weight[o, G] = 1
            m.v.weight[o + 1, TP[OPP[h]]] = 1
            m.o.weight[GD[h], o] = 1
            m.o.weight[RD[h], o + 1] = 1

        u = 0
        def step_into(x, coefs, const, tok_coefs=None):
            nonlocal u
            for shift, sign in ((0.2, 1), (-0.2, -1)):
                for dim, cf in coefs.items():
                    m.mlp_in.weight[u, dim] = K * cf
                if tok_coefs:
                    for dim, cf in tok_coefs.items():
                        m.mlp_tok.weight[u, dim] = K * cf
                m.mlp_in.bias[u] = K * (const + shift)
                m.mlp_out.weight[x, u] = sign
                u += 1
            clear(x)
        def clear(x):
            nonlocal u
            for sign in (1, -1):
                m.mlp_in.weight[u, x] = sign
                m.mlp_out.weight[x, u] = -sign
                u += 1

        w_in = {} if fresh_in else {WALL: -2}
        w_tk = {WALL: -2} if fresh_in else {}
        step_into(G, {G: 1, **w_in, **{g: 1 for g in GD}}, -0.5, {**w_tk, **({GOAL: 1} if fresh_in else {})})
        for d in range(4):
            step_into(P[d], {P[d]: 2, GD[d]: 1, G: -1, **w_in}, -0.5, w_tk)
        step_into(T, {T: 2, **w_in, **{r: 1 for r in RD}}, -0.5, {**w_tk, **({START: 2} if fresh_in else {})})
        for e in range(4):
            step_into(TP[e], {T: 2, **w_in, P[e]: 4, **{r: 1 for r in RD}}, -4.5, w_tk)
        for x in GD + RD:
            clear(x)

        m.readout.weight[0, T] = 2
        m.readout.bias[0] = -1
    return m


def noisy(sigma, mult=False, seed=0, fresh_pos=False, fresh_in=False):
    torch.manual_seed(seed)
    m = make(fresh_pos=fresh_pos, fresh_in=fresh_in)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(sigma * torch.randn_like(p) * (p.abs() if mult else 1))
    return m


def solved(m, n, count=16, loops=None):
    t, _ = maze.batch(n, count, rng=random.Random(n))
    with torch.no_grad():
        o = (m(t.cuda(), loops or 2 * n * n) > 0).cpu().numpy()
    return sum(maze.check(g, p)["shortest"] for g, p in zip(t.numpy(), o))


if __name__ == "__main__":
    m = make(fresh_pos=True, fresh_in=True).cuda()
    for n in (2, 5, 12):
        print(f"{n}x{n}: {solved(m, n, 64, 4 * n * n + 4)}/64")
