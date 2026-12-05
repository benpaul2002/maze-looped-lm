import sys, random
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import maze
from model import features, load_ckpt

src = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
if src == "hand":
    import handwrite
    m = handwrite.make()
else:
    m, _ = load_ckpt(src)
m = m.cuda().eval()

B, L = 4, 2 * n * n
tok, y = maze.batch(n, B, rng=random.Random(7))
H = W = 2 * n + 1
N = H * W
rc = np.stack(np.meshgrid(np.arange(H), np.arange(W), indexing="ij"), -1).reshape(N, 2)
dist = torch.tensor(np.abs(rc[:, None] - rc[None]).sum(-1), dtype=torch.float32).cuda()
near = (dist <= 1).float()
g = tok.numpy()
dS = np.stack([maze.bfs(gi, maze.find(gi, maze.START)) for gi in g]).reshape(B, N)
dG = np.stack([maze.bfs(gi, maze.find(gi, maze.GOAL)) for gi in g]).reshape(B, N)
open_ = torch.tensor(g.reshape(B, N) != 0).cuda()
si = torch.tensor([int(np.argmax(gi.reshape(-1) == maze.START)) for gi in g]).cuda()
gi_ = torch.tensor([int(np.argmax(gi.reshape(-1) == maze.GOAL)) for gi in g]).cuda()

stats, change, signs = [], [], []
with torch.no_grad():
    x = m.embed(features(tok.cuda()))
    m.set_grid(H, W, x.device, tok.cuda())
    for t in range(L):
        x2, a = m.block(x)
        change.append((x2 - x).norm(dim=-1))
        x = x2
        w = open_.float()[:, None, :]
        s = torch.stack([
            (a * dist).sum(-1),
            (a * near).sum(-1),
            a.gather(-1, si.view(B, 1, 1, 1).expand(B, a.shape[1], N, 1))[..., 0],
            a.gather(-1, gi_.view(B, 1, 1, 1).expand(B, a.shape[1], N, 1))[..., 0],
            -(a * (a + 1e-12).log()).sum(-1),
        ], -1)
        stats.append(((s * w[..., None]).sum(2) / w.sum(-1)[..., None]).mean(0).cpu())
        out = m.readout(x).view(B, H, W)
        signs.append(out.view(B, N) > 0)
    change = torch.stack(change, 1)
    signs = torch.stack(signs, 1)

stats = torch.stack(stats)
pred = (out > 0).cpu().numpy()
print(f"{src}  n={n}  loops={L}  solved {sum(maze.check(gi, p)['shortest'] for gi, p in zip(g, pred))}/{B}")
names = ["mean dist", "self+nbrs", "start", "goal", "entropy"]
for part, sl in [("first 10% loops", slice(0, max(1, L // 10))), ("all loops", slice(None)), ("last 10% loops", slice(-max(1, L // 10), None))]:
    print(" ", part)
    for h in range(stats.shape[1]):
        v = stats[sl, h].mean(0)
        print(f"    head {h}: " + "  ".join(f"{k} {x:.3g}" for k, x in zip(names, v.tolist())))
print(f"  (uniform: mean dist {dist.mean().item():.3g}, entropy {np.log(N):.3g})")

rel = change / change.amax(1, keepdim=True).clamp_min(1e-12)
idx = torch.arange(L).cuda().view(1, L, 1)
last = ((rel > 0.05) * idx).amax(1).cpu().numpy()
mask = g.reshape(B, N) != 0
def corr(a, b):
    return float("nan") if a[mask].std() == 0 or b[mask].std() == 0 else np.corrcoef(a[mask], b[mask])[0, 1]
print(f"  settle time vs dG/dS/max:   {corr(last, dG):.2f} / {corr(last, dS):.2f} / {corr(last, np.maximum(dS, dG)):.2f}")
flip = ((signs != signs[:, -1:]) * (idx + 1)).amax(1).cpu().numpy()
print(f"  decision time vs dG/dS/max: {corr(flip, dG):.2f} / {corr(flip, dS):.2f} / {corr(flip, np.maximum(dS, dG)):.2f}")
print(f"  mean decision time {flip[mask].mean():.1f}/{L}; never flip {(flip[mask] == 0).mean():.2f}")

name = "hand" if src == "hand" else src.replace(".pt", "")
fig, ax = plt.subplots(1, 4, figsize=(16, 4))
ax[0].imshow(g[0] != 0, cmap="gray"); ax[0].set_title("maze (S/G)")
for v, c in ((maze.START, "lime"), (maze.GOAL, "red")):
    r_, c_ = maze.find(g[0], v); ax[0].scatter([c_], [r_], c=c, s=30)
ax[1].imshow(np.where(mask[0], flip[0], np.nan).reshape(H, W), cmap="viridis"); ax[1].set_title("decision time")
ax[2].imshow(np.where(mask[0], np.maximum(dS[0], dG[0]), np.nan).reshape(H, W), cmap="viridis"); ax[2].set_title("max(dS, dG)")
ax[3].plot(stats[:, :, 0].numpy()); ax[3].set_title("mean attn dist / head"); ax[3].set_xlabel("loop")
for a_ in ax[:3]:
    a_.axis("off")
plt.tight_layout()
plt.savefig(f"{name}_n{n}.png", dpi=80)
print(f"  saved {name}_n{n}.png")
