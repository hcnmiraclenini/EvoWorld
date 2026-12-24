"""起峰、延续、退出与再起峰。用历史相位和训练模板估计事件概率。"""

import torch.nn.functional as F
import math
from torch import nn
import torch
from .features import clock


def normal(x):
    return (x - x.mean(-1, True)) / x.std(-1, keepdim=True).clamp_min(0.15)


class PeakState(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(
            nn.Linear(96 * 4 + 24, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.13),
            nn.Linear(192, 128),
            nn.SiLU(),
        )
        self.day = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2 * 24 * 5))
        self.short = nn.Sequential(nn.Linear(128 + 24, 80), nn.SiLU(), nn.Linear(80, 36))
        self.channel = nn.Sequential(nn.Linear(128, 32), nn.SiLU(), nn.Linear(32, 4))

    def forward(self, x, nb, p, tab, week, c, H, aug=0):
        dev = x.device
        B = len(x)
        lag = torch.arange(-96, 0, device=dev)
        t = torch.arange(H, device=dev)
        a = (p[:, None] + lag) % 168
        step = (p[:, None] + t) % 168
        wk = week[a // 24].float()
        phase = step % 24 + 24 * week[step // 24].long()
        seasonal = tab[a, c[:, None]]
        future = tab[step, c[:, None]]
        lo = x.kthvalue(24, dim=-1, keepdim=True).values
        amp = (x.amax(-1, True) - lo).clamp_min(1.0)
        # Treat a break in scale as evidence against the long-run seasonal prior.
        trust = (((x - seasonal).square().mean(-1, True) + 0.05).sqrt() - 0.55).clamp(0, 2) / 2
        if aug:
            trust = torch.maximum(trust, (torch.rand(B, 1, device=dev) < aug).float())

        z = (x - lo) / amp
        pr = (seasonal - lo) / amp
        prior = (1 - trust) * pr
        j = (torch.arange(24, device=dev)[None, :] - p[:, None]) % 24

        def align(u):
            return u.reshape(B, 4, 24).gather(2, j[:, None].expand(-1, 4, -1))

        d = align(z)
        ds = align(wk)
        nu = align(normal(nb))
        vv = align(prior)
        feat = torch.cat(
            [d.flatten(1), 0.25 * nu.flatten(1), vv.flatten(1), 0.35 * ds.flatten(1), d.amax(1)],
            1,
        )
        h = self.context(feat)
        out = self.day(h).view(B, 48, 5)
        b1, b2, g1, g2 = self.channel(h).unbind(1)
        curves = []
        for work in (0, 1):
            m = (ds == work).float() + 0.14
            curves.append((m * d).sum(1) / m.sum(1))
        profile = torch.cat(curves, 1)
        # The level when no event is active, the event height, entry and exit are separate heads.
        enters, exits, heights, low, shift = out.unbind(-1)
        entering = torch.sigmoid(enters - 3.5 + 4.0 * profile)
        exiting = torch.sigmoid(exits + 0.6 - 2.0 * profile)
        height = 0.32 + 0.78 * torch.sigmoid(heights)
        background = 0.10 + 0.24 * low.tanh() + 0.42 * profile

        def lookup(z):
            return z.gather(1, phase)

        on = lookup(entering)
        off = lookup(exiting)
        slope = z[:, -1:] - z[:, -3:-2]
        age = torch.sigmoid((z[:, -6:] - 0.43) * 14).mean(-1, True)
        initial = torch.sigmoid(14 * (z[:, -1:] - 0.43) + 0.55 * slope - 0.25 * age)
        # Exact parallel scan of q'=(1-exit) q + entry (1-q)
        u = on
        v = 1 - on - off
        k = 1
        while k < H:
            u = torch.cat((u[:, :k], u[:, k:] + v[:, k:] * u[:, :-k]), 1)
            v = torch.cat((v[:, :k], v[:, k:] * v[:, :-k]), 1)
            k *= 2
        q = u + v * initial
        y = lo + amp * (lookup(background) + q * (lookup(height) - lookup(background)))

        bias = ((x - seasonal).mean(1, True)).clamp(-1.5, 1.5)
        calibrated = (
            future + bias * (0.55 + 0.52 * b1[:, None].tanh()) + amp * lookup(shift).tanh() * 0.15
        )
        alpha = (1 - trust) * torch.sigmoid(1.0 + b2[:, None])
        pred = y + alpha * (calibrated - y)
        short = self.short(torch.cat([h, z[:, -12:], 0.2 * normal(nb)[:, -12:]], 1))
        pred = pred + amp * F.pad(0.25 * short, (0, H - 36)) * torch.exp(-t / 9)
        return pred, q, on, off, lo, amp, y


class Pulse(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(96 * 5 + 168 + 7 + 4, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.14),
            nn.Linear(384, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        self.period = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 336))
        self.short = nn.Sequential(nn.Linear(256 + 3 * 24, 144), nn.GELU(), nn.Linear(144, 48))
        self.adjust = nn.Linear(256, 4)

    def forward(self, x, nb, p, c, tab, H, aug=False):
        dv = x.device
        N = len(x)
        m = x.mean(-1, True)
        sd = x.var(-1, keepdim=True).add(0.08).sqrt()
        z = (x - m) / sd
        u = (nb - nb.mean(-1, True)) / (nb.var(-1, keepdim=True) + 0.06).sqrt()
        curve = tab.T[c]
        l = torch.arange(-96, 0, device=dv)
        ix = (p[:, None] + l) % 168
        prior = curve.gather(1, ix)
        mu = prior.mean(1, True)
        sc = (prior.var(1, keepdim=True) + 0.08).sqrt()
        cost = ((x - prior).square().mean(-1, True) + 0.01).sqrt()
        shape = (curve - mu) / sc
        d = shape.gather(1, ix)
        err = ((x - prior) / sd).clamp(-3, 3)
        rel = (cost / (sc + 0.5)).clamp(0.03, 3)
        if aug:
            drop = torch.rand(N, 1, device=dv) < 0.18
            shape = shape.masked_fill(drop, 0)
            d = d.masked_fill(drop, 0)
            err = err.masked_fill(drop, 0)
            u = u.masked_fill(torch.rand(N, 1, device=dv) < 0.12, 0)
        # Reindex history by clock hour, preserving cycle order.
        b = torch.arange(96, device=dv)[None]
        a = (b - p[:, None]) % 24 + 24 * (b // 24)

        def align(v):
            return v.gather(1, a)

        anchor = (p[:, None] + torch.arange(7, device=dv) * 24) % 168
        day = (anchor // 24).float() / 6
        t = torch.arange(H, device=dv)
        addr = (p[:, None] + t) % 168
        time = 2 * math.pi * p[:, None] / 168
        h = self.enc(
            torch.cat(
                [
                    align(z),
                    align(u) * 0.45,
                    align(d) * 0.48,
                    align(err) * 0.38,
                    align((z - 0.85).relu()),
                    0.35 * shape,
                    day,
                    rel,
                    (sd / sc).log().clamp(-2, 2),
                    time.cos(),
                    time.sin(),
                ],
                1,
            )
        )
        raw, g = self.period(h).chunk(2, 1)
        scale, shift, bias, slow = self.adjust(h).chunk(4, 1)
        # Use either the new shape or a locally rescaled period. Cap trust under drift.
        trust = (g + 1.1 - 1.35 * rel).sigmoid()
        ref = (1 + 0.26 * scale.tanh()) * shape + 0.26 * shift.tanh()
        orbit = trust * ref + (1 - trust) * raw
        delta = self.short(torch.cat([h, z[:, -24:], u[:, -24:], err[:, -24:]], 1))
        pred = (
            orbit.gather(1, addr)
            + 0.33 * bias * torch.exp(-t / 37)
            + 0.22 * slow * (1 - torch.exp(-t / 140))
        )
        pred = pred + F.pad(delta, (0, H - 48)) * torch.exp(-t / 14)
        return m + sd * pred, sd


def forecast(X, pack, H):
    m, G, tab = pack
    B, C, L = X.shape
    p = clock(X, tab, "Traffic")
    stat = torch.arange(C, device=X.device).repeat(B)
    a = m(X.flatten(0, 1), (G @ X).flatten(0, 1), p.repeat_interleave(C), stat, tab, H)
    return a[0].reshape(B, C, H)


def std(x):
    return (x - x.mean(-1, True)) / (x.var(-1, keepdim=True) + 0.05).sqrt()


class Hazard(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(96 * 6 + 168 * 2 + 12, 448),
            nn.LayerNorm(448),
            nn.GELU(),
            nn.Dropout(0.14),
            nn.Linear(448, 288),
            nn.LayerNorm(288),
            nn.GELU(),
        )
        self.orbit = nn.Sequential(nn.Linear(288, 384), nn.GELU(), nn.Linear(384, 168 * 4))
        self.delta = nn.Sequential(nn.Linear(288 + 96, 192), nn.GELU(), nn.Linear(192, 72 * 3))
        self.shift = nn.Linear(288, 4)

    def forward(self, x, nb, p, c, tab, th, H, train_aug=False):
        n = len(x)
        dev = x.device
        t = torch.arange(H, device=dev)
        lag = torch.arange(-96, 0, device=dev)
        ix = (p[:, None] + lag) % 168
        addr = (p[:, None] + t) % 168
        v = tab.T[c]
        pr = v.gather(1, ix)
        mu = x.mean(1, True)
        s = (x.var(1, keepdim=True) + 0.055).sqrt()
        z = (x - mu) / s
        u = std(nb)
        ref = (v - pr.mean(1, True)) / (pr.var(1, keepdim=True) + 0.05).sqrt()
        res = ((x - pr) / s).clamp(-4, 4)
        trust = ((x - pr).square().mean(1, True) + 0.01).sqrt() / (s + 0.25)
        pos = torch.arange(96, device=dev)[None, :]
        a = (pos - p[:, None]) % 24 + 24 * (pos // 24)

        def aligned(k):
            return k.gather(1, a)

        on = (x > th).float()
        high = (th - mu) / s
        focus = (x - th) / s
        weekly = x.new_zeros(n, 168).scatter_(1, ix, z)
        mask = x.new_zeros(n, 168).scatter_(1, ix, 1.0)
        time = 2 * math.pi * p[:, None] / 168
        meta = torch.cat(
            [
                trust,
                s.log(),
                mu.clamp(-2, 2),
                high.clamp(-3, 3),
                time.cos(),
                time.sin(),
                (time * 7).cos(),
                (time * 7).sin(),
                z[:, -1:],
                on.mean(1, True),
                z.amax(1, True),
                z.amin(1, True),
            ],
            1,
        )
        if train_aug:
            keep = torch.rand(n, 1, device=dev) > 0.10
            res = res * keep
            ref = ref * keep
            u = u * (torch.rand(n, 1, device=dev) > 0.10)
        a0 = torch.cat(
            [
                aligned(z),
                0.45 * aligned(u),
                0.45 * aligned(res),
                0.42 * aligned(ref.gather(1, ix)),
                0.6 * aligned(on),
                0.32 * aligned(focus.relu().clamp_max(4)),
                0.60 * weekly,
                0.38 * ref + 0.12 * mask,
                meta,
            ],
            1,
        )
        h = self.encoder(a0)
        var, gate, peak, post = self.orbit(h).chunk(4, 1)
        offset, slow, scale, b = self.shift(h).chunk(4, 1)
        mix = (gate + 1.0 - 1.6 * trust).sigmoid()
        temp = (1 + 0.28 * scale.tanh()) * ref + 0.20 * b.tanh()
        week = (1 - mix) * var + mix * temp
        near = self.delta(torch.cat([h, z[:, -24:], u[:, -24:], res[:, -24:], on[:, -24:]], 1))

        def short(q):
            return F.pad(q, (0, H - 72)) * torch.exp(-t / 19)

        def read(q):
            return q.gather(1, addr)

        y, a, b = near.chunk(3, 1)
        pulse = read(peak) - 2.6 + short(a)
        exit = read(post) - 2.1 + short(b)
        main = (
            read(week)
            + short(y)
            + 0.26 * offset * torch.exp(-t / 70)
            + 0.18 * slow * (1 - torch.exp(-t / 120))
        )
        return mu + s * main, pulse, exit, s


def forecast_h(X, pack, H):
    m, z = pack
    B, C, _ = X.shape
    c = torch.arange(C, device=X.device).repeat(B)
    p = clock(X, z["tab"], "Traffic").repeat_interleave(C)
    y, a, b, s = m(
        X.flatten(0, 1), (z["G"] @ X).flatten(0, 1), p, c, z["tab"], z["th"][c, None], H
    )

    def view(q):
        return q.reshape(B, C, -1)

    return view(y), view(a).sigmoid(), view(b).sigmoid(), view(s)


def retreat(y, on, off, s, th):
    # A later drop is plausible if both the learned post-peak state and a fading
    # upper tail agree. A strong new event must not be dampened for an old decline.
    hi = th[None, :, None]
    tail = F.pad(y[..., :-1], (1, 0), mode="replicate")
    fall = ((tail - y) / (s + 0.1)).clamp(0, 1)
    risk = (off / (on + off + 0.08)).clamp(0, 1)
    band = torch.exp(-((y - hi) / (0.38 * s + 0.09)).abs())
    return -(0.05 + 0.34 * s) * risk * (0.35 + 0.65 * fall) * band


class Crest(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(96 * 7 + 168 * 3 + 16, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(0.16),
            nn.Linear(512, 320),
            nn.LayerNorm(320),
            nn.SiLU(),
        )
        self.week = nn.Sequential(nn.Linear(320, 448), nn.SiLU(), nn.Linear(448, 168 * 5))
        self.near = nn.Sequential(nn.Linear(320 + 24 * 5, 288), nn.SiLU(), nn.Linear(288, 96 * 4))
        self.gain = nn.Linear(320, 4)

    def forward(self, x, nb, globalx, p, c, tab, tops, th, H, augment=False):
        n = len(x)
        dev = x.device
        t = torch.arange(H, device=dev)
        past = torch.arange(-96, 0, device=dev)
        ix = (p[:, None] + past) % 168
        dest = (p[:, None] + t) % 168
        # Robust level / range, with an amplitude floor to protect quiet channels.
        mu = x.mean(1, True)
        s = (x.var(1, keepdim=True) + 0.045).sqrt()
        z = (x - mu) / s
        neighbor = std(nb)
        globalz = std(globalx)
        v = tab.T[c]
        u = tops.T[c]
        prior = v.gather(1, ix)
        sc = (prior.var(1, keepdim=True) + 0.048).sqrt()
        seasonal = (v - prior.mean(1, True)) / sc
        surge = ((u - v) / sc).clamp(0, 4)
        devs = ((x - prior) / s).clamp(-3.5, 3.5)
        rel = ((th - mu) / s).clamp(-3, 4)
        # Predict a conditional mean and its decomposition below/above a robust local knee.
        knee = (0.45 * rel + 0.55 * z.topk(8, 1).values[:, -1:]).clamp(0.55, 2.1)
        trust = ((x - prior).square().mean(1, True) + 0.01).sqrt() / (s + 0.25)
        a = ((past[None] - p[:, None]) % 24) + 24 * ((past + 96) // 24)

        def al(q):
            return q.gather(1, a)

        def wk(q):
            return x.new_zeros(n, 168).scatter_(1, ix, q)

        tau = p[:, None] * (math.pi / 84.0)
        d = z.reshape(n, 4, 24)
        maxday = d.amax(-1)
        meta = torch.cat(
            [
                s.log(),
                mu.clamp(-2, 2),
                trust,
                rel,
                knee,
                z.amax(1, True),
                z.amin(1, True),
                z[:, -1:],
                tau.sin(),
                tau.cos(),
                (7 * tau).sin(),
                (7 * tau).cos(),
                maxday,
            ],
            1,
        )
        ok = 1
        ng = 1
        if augment:
            ok = (torch.rand(n, 1, device=dev) > 0.115).float()
            ng = (torch.rand(n, 1, device=dev) > 0.16).float()
        h = self.encode(
            torch.cat(
                [
                    al(z),
                    0.62 * al(neighbor) * ng,
                    0.26 * al(globalz),
                    0.55 * al(devs) * ok,
                    0.45 * al(seasonal.gather(1, ix)) * ok,
                    0.52 * al((z - knee).relu()),
                    0.40 * al((z > knee).float()),
                    0.58 * wk(z) + 0.095 * wk(torch.ones_like(z)),
                    0.46 * seasonal * ok,
                    0.32 * surge * ok,
                    meta,
                ],
                1,
            )
        )
        level, gate, odds, cap, exc = self.week(h).chunk(5, 1)
        g1, g2, g3, g4 = self.gain(h).chunk(4, 1)
        temp = seasonal * (1 + 0.38 * g1.tanh()) + 0.24 * g2.tanh()
        mix = (gate + 1.0 - 1.8 * trust).sigmoid()
        ref = (1 - mix) * level + mix * temp
        near = self.near(
            torch.cat(
                [h] + [w[:, -24:] for w in (z, neighbor, globalz, devs, (z - knee).relu())], 1
            )
        )

        def hop(q, r):
            return q.gather(1, dest) + F.pad(r, (0, H - 96)) * torch.exp(-t / 33)

        a, b, k, j = near.chunk(4, 1)
        direct = (
            hop(ref, a) + 0.28 * g3 * torch.exp(-t / 64) + 0.21 * g4 * (1 - torch.exp(-t / 124))
        )
        logits = hop(odds, b) - 2.5
        floor = hop(cap, k)
        height = F.softplus(hop(exc, j))
        implicit = floor + logits.sigmoid() * height
        y = 0.69 * direct + 0.31 * implicit
        return mu + s * y, s, knee, logits, floor, height, direct


def meantraffic(x):
    return x.clamp(-2.5, 3.0).mean(-1)


def crest(X, pack, H):
    m, z = pack
    B, C, _ = X.shape
    c = torch.arange(C, device=X.device).repeat(B)
    p = clock(X, z["tab"], "Traffic").repeat_interleave(C)
    g = meantraffic(X.transpose(1, 2)).repeat_interleave(C, 0)
    a = m(
        X.flatten(0, 1),
        (z["G"] @ X).flatten(0, 1),
        g,
        p,
        c,
        z["tab"],
        z["tops"],
        z["th"][c, None],
        H,
    )
    return [v.reshape(B, C, -1) for v in a]
