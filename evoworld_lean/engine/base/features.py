"""从 96 步观测构造周期、局部响应和邻域特征。"""

import torch.nn.functional as F
import math
import torch

PER = {
    "ETTh1": 24,
    "ETTh2": 24,
    "ETTm1": 96,
    "ETTm2": 96,
    "Weather": 144,
    "PEMS03": 288,
    "PEMS08": 288,
    "Electricity": 24,
    "Traffic": 24,
}


def spec34(L, peaks):
    # Compute exact FIR weights of finite-window IIR recurrences by applying them to impulses.
    unit = torch.eye(L, dtype=torch.float64)
    mean = unit[:, 0]
    r = 2 ** (-1 / 384)
    rr = 2 ** (-torch.logspace(0, math.log10(192), 8, dtype=torch.float64).reciprocal())
    f = torch.tensor(list(peaks) + [1 / 8, 1 / 16, 1 / 48, 1 / 128], dtype=torch.float64)
    rc = 2 ** (
        -torch.logspace(math.log10(4), math.log10(160), 12, dtype=torch.float64).reciprocal()
    )
    poles = torch.polar(rc, 2 * math.pi * f)
    slow = mean[:, None].expand(-1, 8)
    z = torch.zeros((L, 12), dtype=torch.complex128)
    innovation = []
    for x in unit.T:
        innovation.append(x - mean)
        z = z * poles + (1 - rc) * (x - mean)[:, None]
        slow = rr * slow + (1 - rr) * x[:, None]
        mean = r * mean + (1 - r) * x
    var = torch.stack(innovation, 1) * torch.sqrt(
        (1 - r) * r ** torch.arange(L - 1, -1, -1, dtype=torch.float64)
    )
    M = torch.cat([slow, z.real, z.imag, mean[:, None]], 1)
    return M.float(), var.float()


def update_x(a, K):
    # [pairs,L] -> [pairs,K,features]. Previous block remains visible for every k.
    v, mu = torch.var_mean(a, 1, correction=0, keepdim=True)
    x = (a - mu) / (v + 0.0001).sqrt()
    sm = x.flip(1).cumsum(1)
    sq = x.flip(1).square().cumsum(1)
    k = K[None]
    e = sm[:, K - 1] / k
    b = (sm[:, 2 * K - 1] - sm[:, K - 1]) / k
    sigma = (sq[:, K - 1] / k - e * e).clamp_min(0).sqrt()
    level = x[:, -1:].expand_as(e)
    day = x[:, -min(24, a.shape[1]) :].mean(1, True).expand_as(e)
    d = e - b
    f = torch.stack(
        [
            torch.ones_like(e),
            d,
            e,
            b,
            level,
            sigma,
            day,
            level - e,
            d.abs(),
            e.abs(),
            b.abs(),
            level.abs(),
            (level - e).abs(),
            day.abs(),
            e * b,
            sigma * d,
            d * d,
            e * e,
            level * day,
            level * d,
            (d * level).tanh(),
            (d * day).tanh(),
            (e * day).tanh(),
            (sigma * e).tanh(),
        ],
        2,
    )
    return f.clamp(-6, 6)


def timebank(t, tau):
    # Evaluated by powers of a diagonal transition. No dependence on requested future horizon.
    return torch.stack(
        [torch.ones_like(t)] + [torch.exp(-t / v) for v in (tau / 4, tau, tau * 4)], 1
    )


def response(F, util):
    # [N,4,24] and [4,24,8]
    return (
        torch.bmm(F.transpose(0, 1).contiguous(), util).transpose(0, 1).reshape(len(F), 4, 4, 2)
    )


def wide(n):
    return n in ["Electricity", "Traffic", "PEMS03", "PEMS08"]


def clock(x, tab, n):
    if not wide(n):
        return torch.zeros(len(x), device=x.device, dtype=torch.long)
    dt = x.device
    lag = torch.arange(-96, 0, device=dt)
    if n.startswith("PEMS"):
        lag = lag[::6]
    phase = torch.arange(len(tab), device=dt)
    t = tab[(phase[:, None] + lag) % len(tab)]
    y = x.transpose(1, 2)[:, lag].clamp(-4, 4)
    # Center per channel, ignoring absolute seasonal load.
    y = (y - 0.87 * y.mean(1, True)).flatten(1)
    t = (t - 0.87 * t.mean(1, True)).flatten(1)
    return (2 * y @ t.T - t.square().sum(1)).argmax(1)


def hist(x, i):
    return x[i[:, None] + torch.arange(-96, 0, device=x.device)].transpose(1, 2).contiguous()


def time_basis(n, H, device):
    D = PER[n]

    t = torch.arange(H, device=device).float()
    # Modes describe absolute time, never depend on the final horizon.
    w = 48 if n.startswith("PEMS") else D if n not in ["Electricity", "Traffic"] else 168
    slot = F.one_hot(t.long() % w, w).T.float()
    tau = torch.tensor(
        [0.65, 2.0, 5.0, 12.0, 24.0, 48.0, 96.0, 192.0, 336.0, 720.0], device=device
    )
    decay = torch.exp(-t[None] / tau[:, None])
    day = F.one_hot(t.long() % min(D, 144), min(D, 144)).T.float()
    z = torch.cat(
        [
            torch.ones_like(t)[None],
            decay,
            slot,
            day * decay[5:6],
            day * decay[7:8],
            F.one_hot(t.long().clamp_max(48), 49).T[:48].float(),
        ]
    )
    return z


def context(d, i):
    ix = i[:, None] + d.lag
    a = d.x[ix].transpose(1, 2)
    ix2 = (d.idx[i, None] + d.lag) % len(d.tab)
    x = a - d.tab[ix2].transpose(1, 2)
    u = x.mean(-1)
    s = (x.var(-1, correction=0) + 0.01).sqrt()
    z = (x - u[..., None]) / s[..., None]
    bins = z.unflatten(-1, (8, 12)).mean(-1)
    short = x[..., -12:].mean(-1)
    prev = x[..., -36:-12].mean(-1)
    glob = u.mean(1, True).expand_as(u)
    near = u @ d.G.T
    dn = (short - u) @ d.G.T
    spread = s @ d.G.T
    phi = 2 * math.pi * d.idx[i, None].float() / PER[d.n] + torch.zeros_like(u)

    f = [
        u,
        u.abs(),
        s.log(),
        short - u,
        short - prev,
        near,
        near - u,
        glob,
        glob - u,
        dn,
        spread.log(),
        phi.sin(),
        phi.cos(),
        a.mean(-1),
        a[..., -1],
        x[..., -1] - short,
    ]
    X = torch.cat([torch.stack(f, -1).clamp(-4, 4), bins.clamp(-3, 3)], -1)
    return X, torch.stack([u, near, glob, short - u, short - prev, dn, s], -1), bins


def grouper(tab):
    # Cluster the two lower-activity weekdays using average level only, no dates.
    daily = tab.view(7, 24, -1).mean((1, 2))
    return daily.argsort().argsort() >= 2


def recent(history, phase, tab, H):
    """B x 96 x channels -> two 168-period cycles aligned with forecast index.
    Index t is relative to the first future step. Never consumes future labels.
    """
    dev = history.device
    B, L, C = history.shape
    assert L == 96 and tab.shape[0] == 168
    t = torch.arange(168, device=dev)
    lag = torch.arange(-L, 0, device=dev)
    ref = tab[(phase[:, None] + lag) % 168]
    e = history - ref
    scale = e.var(1, correction=0).add(0.007).sqrt()
    grp = grouper(tab)
    future = grp[((phase[:, None] + t) % 168) // 24]
    hist = grp[((phase[:, None] + lag) % 168) // 24]
    ix = (t[:, None] % 24) + torch.arange(4, device=dev) * 24
    match = hist[:, ix] == future[:, :, None]
    w = 0.07 + 0.93 * match.float()
    w = w / w.sum(2, True).clamp_min(1.0)
    # 168 phase slots, each carrying one conditional deviation per channel.
    v = (e[:, ix] * w[..., None]).sum(2)
    u = e.view(B, 4, 24, C).mean(1).repeat(1, 7, 1)
    wv = 0.15 * v.roll(1, 1) + 0.70 * v + 0.15 * v.roll(-1, 1)
    ix = torch.arange(H, device=dev) % 168
    return scale, (phase[:, None] + ix) % 168, ix, (u, v, wv)
