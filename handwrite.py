import math, random
import torch
import maze
from model import Looped

WALL, OPEN, START, GOAL, R, C, RR = range(7)
LS, LG, CS, CG, D, AS, AG = 8, 9, 10, 11, 12, 13, 14

BETA = 10.0
GAMMA = 120.0


def make():
    m = Looped()
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
        for i in range(7):
            m.embed.weight[i, i] = 1
        m.embed.weight[LS, START] = 1
        m.embed.weight[LG, GOAL] = 1

        B = 4 * BETA * 64 ** 2
        m.q.weight[0, R] = 2 * B
        m.q.weight[1, C] = 2 * B
        m.q.bias[2] = -B
        m.k.weight[0, R] = 1
        m.k.weight[1, C] = 1
        m.k.weight[2, RR] = 1
        m.v.weight[0, LS] = 1
        m.v.weight[1, LG] = 1
        m.o.weight[AS, 0] = 1
        m.o.weight[AG, 1] = 1

        m.q.bias[16] = GAMMA
        m.k.weight[16, GOAL] = 1
        m.v.weight[16, LS] = -1
        m.v.bias[16] = 1
        m.o.weight[D, 16] = 1

        w = math.exp(-BETA)
        a0, a1, s = 0.2 * w, 0.8 * w, 1 / (0.6 * w)
        M = 2 * s
        for k, (lit, A, cnt) in enumerate([(LS, AS, CS), (LG, AG, CG)]):
            u = 4 * k
            for j, (a, sign) in enumerate([(a0, 1), (a1, -1)]):
                m.mlp_in.weight[u + j, A] = s
                m.mlp_in.weight[u + j, lit] = -M
                m.mlp_in.weight[u + j, WALL] = -M
                m.mlp_in.bias[u + j] = -s * a
                m.mlp_out.weight[lit, u + j] = sign
            m.mlp_in.weight[u + 2, WALL] = -1
            m.mlp_in.weight[u + 2, lit] = -1
            m.mlp_in.bias[u + 2] = 1
            m.mlp_out.weight[cnt, u + 2] = 1
            m.mlp_in.weight[u + 3, A] = 1
            m.mlp_out.weight[A, u + 3] = -1

        m.readout.weight[0, CS] = -1
        m.readout.weight[0, CG] = -1
        m.readout.weight[0, D] = 1
        m.readout.weight[0, WALL] = -1e4
        m.readout.bias[0] = 0.5
    return m


def evaluate(m, n, count, extra=0.0, loops=None, bs=8, seed=0):
    rng = random.Random(seed)
    loops = loops or 2 * n * n
    valid = short = 0
    for i in range(0, count, bs):
        tok, _ = maze.batch(n, min(bs, count - i), extra, rng)
        with torch.no_grad():
            out = m(tok.cuda(), loops)
        for g, o in zip(tok.numpy(), (out > 0).cpu().numpy()):
            r = maze.check(g, o)
            valid += r["valid"]
            short += r["shortest"]
    return valid, short


if __name__ == "__main__":
    m = make().cuda()
    tok, _ = maze.batch(6, 1, rng=random.Random(3))
    with torch.no_grad():
        out = m(tok.cuda(), 72)
    print(maze.show(tok[0].numpy(), (out[0] > 0).cpu().numpy()))
    for n, count, bs in [(2, 200, 50), (5, 200, 50), (12, 200, 20), (20, 50, 5), (30, 20, 2)]:
        for extra in (0, 0.2):
            v, s = evaluate(m, n, count, extra, bs=bs)
            print(f"{n:2d}x{n:<2d} extra={extra}: valid {v}/{count}  shortest {s}/{count}", flush=True)
