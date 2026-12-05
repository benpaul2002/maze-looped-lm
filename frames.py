import sys, random
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import maze
from model import features, load_ckpt

m, _ = load_ckpt(sys.argv[1])
m = m.cuda().eval()
n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
tok, y = maze.batch(n, 1, rng=random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 7))
H = W = 2 * n + 1
L = 2 * n * n
shots = sorted(set(t for t in [1, 2, 4, 8, 16, 32, 64, 128, L // 2, L] if t <= L))
pics = {}
with torch.no_grad():
    x = m.embed(features(tok.cuda())); m.set_grid(H, W, x.device, tok.cuda())
    for t in range(1, L + 1):
        x, _ = m.block(x)
        if t in shots:
            pics[t] = torch.sigmoid(m.readout(x)).view(H, W).cpu().numpy()
g = tok[0].numpy()
print("final check:", maze.check(g, pics[L] > 0.5))
fig, ax = plt.subplots(2, (len(shots) + 2) // 2, figsize=(3 * ((len(shots) + 2) // 2), 6))
ax = ax.ravel()
ax[0].imshow(np.where(g == 0, 0, 1) + 2 * y[0].numpy(), cmap="magma"); ax[0].set_title("maze + true path")
for i, t in enumerate(shots):
    ax[i + 1].imshow(np.where(g == 0, np.nan, pics[t]), cmap="viridis", vmin=0, vmax=1); ax[i + 1].set_title(f"loop {t}")
for a_ in ax: a_.axis("off")
plt.tight_layout(); out = sys.argv[1].replace(".pt", f"_frames_n{n}.png"); plt.savefig(out, dpi=70); print("saved", out)
