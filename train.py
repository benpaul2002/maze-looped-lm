import argparse, random, time
import torch
import torch.nn.functional as F
import maze
from model import Looped

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--min_n", type=int, default=3)
p.add_argument("--max_n", type=int, default=12)
p.add_argument("--loops", type=str, default="2n2")
p.add_argument("--norm", action="store_true")
p.add_argument("--post_norm", action="store_true")
p.add_argument("--init_scale", type=float, default=0.01)
p.add_argument("--attn", default="softmax")
p.add_argument("--topk", type=int, default=5)
p.add_argument("--fresh_pos", action="store_true")
p.add_argument("--fresh_in", action="store_true")
p.add_argument("--pos_mode", default="none")
p.add_argument("--curriculum", action="store_true")
p.add_argument("--init", default="random")
p.add_argument("--noise", type=float, default=0.0)
p.add_argument("--resume", default="")
p.add_argument("--out", default="runs/base.pt")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

torch.manual_seed(args.seed)
rng = random.Random(args.seed)
loops = lambda n: 2 * n * n if args.loops == "2n2" else int(args.loops)

if args.init in ("hand", "hand2"):
    if args.init == "hand2":
        import handwrite2
        m = handwrite2.make(fresh_pos=args.fresh_pos, fresh_in=args.fresh_in)
    else:
        import handwrite
        m = handwrite.make()
    m.attn = args.attn
    with torch.no_grad():
        for q in m.parameters():
            q.add_(args.noise * torch.randn_like(q))
    m = m.cuda()
else:
    m = Looped(norm=args.norm, post_norm=args.post_norm, attn=args.attn, topk=args.topk,
               fresh_pos=args.fresh_pos, fresh_in=args.fresh_in, pos_mode=args.pos_mode).cuda()
    with torch.no_grad():
        for l in (m.o, m.mlp_out):
            l.weight.mul_(args.init_scale)
            l.bias.zero_()

opt = torch.optim.Adam(m.parameters(), lr=args.lr)
start_step, log = 0, []
if args.resume:
    ck = torch.load(args.resume, weights_only=False)
    m.load_state_dict(ck["model"])
    if "opt" in ck:
        opt.load_state_dict(ck["opt"])
        for g in opt.param_groups:
            g["lr"] = args.lr
    log = list(ck.get("log", []))
    start_step = log[-1][0] if log else 0
    print(f"resumed {args.resume} from step {start_step}", flush=True)


def solved(n, count, bs=16):
    r = random.Random(1000 + n)
    ok = 0
    for i in range(0, count, bs):
        tok, _ = maze.batch(n, min(bs, count - i), rng=r)
        with torch.no_grad():
            out = m(tok.cuda(), loops(n))
        ok += sum(maze.check(g, o)["shortest"] for g, o in zip(tok.numpy(), (out > 0).cpu().numpy()))
    return ok / count


skipped = 0
ev = {k: solved(k, 32) for k in (5, 12)}
print(f"  solved at step {start_step}:", ev, flush=True)
if not log:
    log.append((0, ev))
t0 = time.time()
for step in range(start_step + 1, args.steps + 1):
    hi = args.max_n
    if args.curriculum:
        hi = args.min_n + round((args.max_n - args.min_n) * min(1, step / (0.7 * args.steps)))
    n = rng.randint(args.min_n, hi)
    tok, y = maze.batch(n, args.bs, rng=rng)
    tok, y = tok.cuda(), y.cuda()
    out = m(tok, loops(n), ckpt=True)
    loss = F.binary_cross_entropy_with_logits(out, y)
    opt.zero_grad()
    if not torch.isfinite(loss):
        skipped += 1
        continue
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    if torch.isfinite(gn):
        opt.step()
    else:
        skipped += 1
    if step % 50 == 0:
        acc = ((out > 0) == (y > 0)).float()
        path_rec = ((out > 0) & (y > 0)).sum().item() / y.sum().item()
        print(f"{step} n={n} loss {loss.item():.4f} pix acc {acc.mean().item():.3f} path recall {path_rec:.3f} "
              f"grad {gn.item():.2g} |out| {out.abs().max().item():.2g} skipped {skipped} {time.time() - t0:.0f}s", flush=True)
    if step % 500 == 0 or step == args.steps:
        ev = {k: solved(k, 32) for k in (5, 12)}
        extra = f"  beta={[round(5 * x, 3) for x in m.alpha.tolist()]}" if args.pos_mode == "decay" else ""
        print(f"  solved: {ev}{extra}", flush=True)
        log.append((step, ev))
        torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "args": vars(args), "log": log}, args.out)
