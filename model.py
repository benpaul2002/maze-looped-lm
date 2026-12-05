import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

POS = 1 / 64
N_IN = 7


def pos_features(H, W, device):
    r = torch.arange(H, device=device).float().view(H, 1).expand(H, W) * POS
    c = torch.arange(W, device=device).float().view(1, W).expand(H, W) * POS
    return torch.stack([r, c, r * r + c * c], -1).view(1, H * W, 3)


def features(tok):
    B, H, W = tok.shape
    pos = pos_features(H, W, tok.device).expand(B, H * W, 3)
    return torch.cat([F.one_hot(tok, 4).float().view(B, H * W, 4), pos], -1)


def sparsemax(z):
    zs = z.sort(-1, descending=True).values
    k = torch.arange(1, z.shape[-1] + 1, device=z.device, dtype=z.dtype)
    cs = zs.cumsum(-1)
    supp = (1 + k * zs > cs).sum(-1, keepdim=True)
    tau = (cs.gather(-1, supp - 1) - 1) / supp
    return (z - tau).clamp_min(0)


def _entmax15_fwd(z):
    z = z / 2
    zs = z.sort(-1, descending=True).values
    k = torch.arange(1, z.shape[-1] + 1, device=z.device, dtype=z.dtype)
    mean = zs.cumsum(-1) / k
    mean_sq = (zs ** 2).cumsum(-1) / k
    delta = (1 - k * (mean_sq - mean ** 2)) / k
    tau = mean - delta.clamp_min(0).sqrt()
    supp = (tau <= zs).sum(-1, keepdim=True)
    return (z - tau.gather(-1, supp - 1)).clamp_min(0) ** 2


class _Entmax15(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z):
        p = _entmax15_fwd(z)
        ctx.save_for_backward(p)
        return p

    @staticmethod
    def backward(ctx, g):
        (p,) = ctx.saved_tensors
        s = p.sqrt()
        dz = g * s
        return dz - s * dz.sum(-1, keepdim=True) / s.sum(-1, keepdim=True)


def entmax15(z):
    return _Entmax15.apply(z)


def _rope(t, cos, sin):
    t1, t2 = t[..., 0::2], t[..., 1::2]
    return torch.stack([t1 * cos - t2 * sin, t1 * sin + t2 * cos], -1).flatten(-2)


class Looped(nn.Module):
    def __init__(self, d=64, heads=4, d_mlp=256, norm=False, post_norm=False, attn="softmax", topk=5,
                 fresh_pos=False, fresh_in=False, pos_mode="none"):
        super().__init__()
        self.attn, self.topk, self.nbr, self.pos, self.tok_oh = attn, topk, None, None, None
        self.fresh_pos, self.fresh_in, self.pos_mode, self.post_norm = fresh_pos, fresh_in, pos_mode, post_norm
        self.dist2 = self.rope_cos = self.rope_sin = None
        self.d, self.h, self.dh = d, heads, d // heads
        self.embed = nn.Linear(N_IN, d)
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        if fresh_pos:
            self.q_pos = nn.Linear(3, d, bias=False)
            self.k_pos = nn.Linear(3, d, bias=False)
        if fresh_in:
            self.q_tok = nn.Linear(4, d, bias=False)
            self.k_tok = nn.Linear(4, d, bias=False)
            self.v_tok = nn.Linear(4, d, bias=False)
            self.mlp_tok = nn.Linear(4, d_mlp, bias=False)
        if pos_mode == "decay":
            self.alpha = nn.Parameter(torch.zeros(heads))
        self.mlp_in, self.mlp_out = nn.Linear(d, d_mlp), nn.Linear(d_mlp, d)
        self.readout = nn.Linear(d, 1)
        use_ln = norm or post_norm
        self.n1 = nn.LayerNorm(d) if use_ln else nn.Identity()
        self.n2 = nn.LayerNorm(d) if use_ln else nn.Identity()

    def attn_weights(self, s):
        if self.attn == "sparsemax":
            return sparsemax(s)
        if self.attn == "entmax":
            return entmax15(s)
        if self.attn == "topk":
            kth = s.topk(self.topk, -1).values[..., -1:]
            return s.masked_fill(s < kth, float("-inf")).softmax(-1)
        if self.attn == "nbr":
            return s.masked_fill(~self.nbr, float("-inf")).softmax(-1)
        return s.softmax(-1)

    def set_grid(self, H, W, dev, tok=None):
        r = torch.arange(H, device=dev).view(H, 1).expand(H, W).reshape(-1)
        c = torch.arange(W, device=dev).view(1, W).expand(H, W).reshape(-1)
        if self.attn == "nbr":
            self.nbr = ((r[:, None] - r[None]).abs() + (c[:, None] - c[None]).abs()) <= 1
        if self.fresh_pos:
            self.pos = pos_features(H, W, dev)
        if self.fresh_in and tok is not None:
            self.tok_oh = F.one_hot(tok, 4).float().view(tok.shape[0], H * W, 4)
        if self.pos_mode == "decay":
            d2 = (r[:, None] - r[None]).float().pow(2) + (c[:, None] - c[None]).float().pow(2)
            self.dist2 = d2.view(1, 1, H * W, H * W)
        elif self.pos_mode == "rope2d":
            half = self.dh // 4
            freqs = 64.0 ** (-torch.arange(half, device=dev).float() / half)
            ang = torch.cat([r.float()[:, None] * freqs, c.float()[:, None] * freqs], -1)
            self.rope_cos = ang.cos().view(1, 1, H * W, -1)
            self.rope_sin = ang.sin().view(1, 1, H * W, -1)

    def block(self, x):
        B, N, _ = x.shape
        h = x if self.post_norm else self.n1(x)
        q, k, v = self.q(h), self.k(h), self.v(h)
        if self.fresh_pos:
            q = q + self.q_pos(self.pos)
            k = k + self.k_pos(self.pos)
        if self.fresh_in:
            q = q + self.q_tok(self.tok_oh)
            k = k + self.k_tok(self.tok_oh)
            v = v + self.v_tok(self.tok_oh)
        q, k, v = (t.view(B, N, self.h, self.dh).transpose(1, 2) for t in (q, k, v))
        if self.pos_mode == "rope2d":
            q = _rope(q, self.rope_cos, self.rope_sin)
            k = _rope(k, self.rope_cos, self.rope_sin)
        s = q @ k.transpose(-1, -2) / self.dh ** 0.5
        if self.pos_mode == "decay":
            s = s - (5.0 * self.alpha).view(1, self.h, 1, 1) * self.dist2
        a = self.attn_weights(s)
        x = x + self.o((a @ v).transpose(1, 2).reshape(B, N, self.d))
        if self.post_norm:
            x = self.n1(x)
        m_in = self.mlp_in(x if self.post_norm else self.n2(x))
        if self.fresh_in:
            m_in = m_in + self.mlp_tok(self.tok_oh)
        x = x + self.mlp_out(F.relu(m_in))
        if self.post_norm:
            x = self.n2(x)
        return x, a

    def forward(self, tok, loops, ckpt=False):
        B, H, W = tok.shape
        x = self.embed(features(tok))
        self.set_grid(H, W, tok.device, tok)
        for _ in range(loops):
            if ckpt and torch.is_grad_enabled():
                x = checkpoint(lambda x: self.block(x)[0], x, use_reentrant=False)
            else:
                x, _ = self.block(x)
        return self.readout(x).view(B, H, W)


def load_ckpt(path):
    ck = torch.load(path, weights_only=False)
    a = ck["args"]
    m = Looped(
        norm=a.get("norm", False),
        post_norm=a.get("post_norm", False),
        attn=a.get("attn", "softmax"),
        topk=a.get("topk", 5),
        fresh_pos=a.get("fresh_pos", False),
        fresh_in=a.get("fresh_in", False),
        pos_mode=a.get("pos_mode", "none"),
    )
    m.load_state_dict(ck["model"])
    return m, ck
