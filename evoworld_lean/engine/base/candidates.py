"""并行候选轨迹。分别估计局部投影、通道联动、日内变化和历史响应。"""

import torch.nn.functional as F
from torch import nn
import torch
from .features import PER, wide, time_basis


class Projected(nn.Module):
    def __init__(self, n, tab, kind):
        super().__init__()
        self.n = n
        self.kind = kind
        self.day = PER[n]
        self.register_buffer("tab", tab)
        c = tab.size(1)
        w = 96 if wide(n) else 128
        self.regime = nn.Parameter(torch.zeros_like(tab)) if wide(n) else None
        self.embed = nn.Parameter(0.025 * torch.randn(c, 8))
        self.fore = nn.Linear(96 * 3 + 8 + 8, w)
        p = 0.14 if wide(n) else 0.34
        self.refine = nn.Sequential(
            nn.LayerNorm(w),
            nn.SiLU(),
            nn.Dropout(p),
            nn.Linear(w, w),
            nn.SiLU(),
            nn.Dropout(p),
            nn.Linear(w, w),
        )
        self.norm = nn.LayerNorm(w)
        self.cross = nn.Linear(w, 32)
        self.admit = nn.Linear(w, 32)
        self.share = nn.Linear(32, w)
        self.gain = nn.Linear(w, 12)
        self.B = None
        k = len(time_basis(n, 48, tab.device))
        self.output = nn.Linear(w, k)
        self.init_phase = nn.Linear(w, 32)
        self.flux = nn.Linear(16, 12)
        self.read = nn.Linear(w, 2)
        self.local = nn.Linear(96, 24)
        self.mask = nn.Dropout(0.05 if wide(n) else 0.12)
        for layer in [self.gain, self.output, self.read, self.flux]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def resize(self, h):
        t = torch.arange(h, device=self.tab.device)
        self.t = t
        self.seq = t.view(-1, 12)[:, 0].float() / 12 + 1
        self.ix = torch.arange(-96, 0, device=self.tab.device)
        self.B = time_basis(self.n, h, self.tab.device)

    def forward(self, x, phase):
        b, c, L = x.shape

        if self.regime is not None:
            tab = self.tab + self.regime
            old = tab[(phase[:, None] + self.ix) % len(tab)].transpose(1, 2)
            new = tab[(phase[:, None] + self.t) % len(tab)].transpose(1, 2)
        else:
            old = torch.zeros_like(x)
            new = 0.0
        va, mu = torch.var_mean(x, -1, correction=0, keepdim=True)
        sc = (va + 0.01).sqrt()
        r = x - old
        v, m = torch.var_mean(r, -1, correction=0, keepdim=True)
        sig = (v + 0.012).sqrt()
        level = r[..., -4:].mean(-1, True)
        amp = ((x - mu) * (old - old.mean(-1, True))).mean(-1, True) / (
            old.var(-1, correction=0, keepdim=True) + 0.12
        )
        unit = (r - m) / sig
        f = torch.cat(
            [m, sig.log(), mu, sc.log(), level - m, amp, old.mean(-1, True), old[..., -1:]], -1
        ).clamp(-3, 3)
        z = self.fore(
            torch.cat(
                [
                    self.mask(unit),
                    0.5 * (x - mu) / sc,
                    0.5 * old.clamp(-3, 3),
                    self.embed.expand(b, -1, -1),
                    f,
                ],
                -1,
            )
        )
        u = z + self.refine(z)
        msg = self.cross(u).tanh().mean(1, True)
        z = self.norm(u + self.share(msg * self.admit(u).sigmoid()))
        g = self.gain(z).tanh()
        s = sig if self.kind == 0 else 0.5 + 0.5 * sig.clamp_max(2)
        bias = (0.22 + 0.22 * g[..., 0:1]) * (level - m)
        wave = self.output(z) @ self.B
        v0 = self.read(z)
        # Two interacting oscillators in each of four coordinates. Closed form parallel scan.
        t = self.seq[None, None, :, None]
        p = self.init_phase(z).view(b, c, 1, 8, 4).tanh()
        a = p[..., 0, :] * 3.14 + t * (0.33 + p[..., 1, :] * 0.2)
        # Closed form for the sum of sines at every lead. Supports a strictly one-pass comparison.
        step = 0.33 + p[..., 1, :] * 0.2
        waveint = (
            (p[..., 0, :] * 3.14 + step * (t + 1) / 2).sin()
            * (step * t / 2).sin()
            / (step / 2).sin()
        )
        phase2 = 1.14 * t + p[..., 2, :] * 3.14 + 0.22 * waveint * p[..., 3, :]
        decay = torch.exp(-t * (0.08 + 0.07 * p[..., 4, :]))
        mag = (1 + 0.45 * p[..., 5, :]) * decay + 0.18
        vel = torch.cat([a.sin() * mag, a.cos() * mag, phase2.sin(), phase2.cos()], -1)
        pulse = self.flux(vel).tanh().flatten(-2)
        base = m + bias + new
        # residual path with a contextual propagation time and independent long-run center
        y = base + s * (
            0.32 * wave
            + 0.23 * v0[..., 0:1]
            + 0.19 * v0[..., 1:2] * torch.exp(-self.t / 36)
            + 0.22 * pulse
        )
        if self.regime is not None:
            y = y + 0.36 * g[..., 1:2] * (new - old.mean(-1, True)) + 0.18 * g[..., 2:3] * m
        if self.day == 24:
            a = self.local(unit)
            prof = (r - m).unflatten(-1, (4, 24))
            lead = self.t % 24
            dev0 = prof.mean(2)[..., lead]
            recent = prof[:, :, 3, lead]
            scale = 0.39 + 0.33 * g[..., 3:4]
            fade = torch.exp(-self.t / (150 + 138 * g[..., 4:5]))
            y = (
                y
                + scale * (0.45 + 0.55 * fade) * dev0
                + (0.06 + 0.18 * g[..., 5:6]) * recent * fade
                + 0.12 * s * a[..., lead]
            )
        return y


class Flow(nn.Module):
    def __init__(self, n, tab, G):
        super().__init__()
        self.n = n
        self.register_buffer("tab", tab)
        self.register_buffer("G", G)
        self.P = nn.Parameter(torch.zeros_like(tab))
        self.C = nn.Parameter(0.01 * torch.randn(tab.shape[1], 12))
        self.dev = tab.device
        self.daily = PER[n] == 24
        self.d = 24 if self.daily else 48
        # temporal fields are observed at native and low frequencies
        self.msg = nn.Linear(96, 24)
        self.obs = nn.Sequential(
            nn.Linear(96 * 3 + 48 + 12 + 12, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(128, 96),
        )
        self.norm = nn.LayerNorm(96)
        self.near = nn.Linear(96, 96)
        self.unify = nn.Linear(96, 96)
        self.control = nn.Linear(96, 96)
        self.f = nn.Linear(96, 48 + 24 * 2 + 8)
        self.param = nn.Linear(96, 2 * 168 if self.daily else 48)
        self.bridge = nn.Linear(96, 12)
        self.dropout = nn.Dropout(0.12)
        for l in [self.param, self.bridge, self.f]:
            nn.init.zeros_(l.weight)
            nn.init.zeros_(l.bias)

    def resize(self, h):
        self.t = torch.arange(h, device=self.dev)
        self.ix = torch.arange(-96, 0, device=self.dev)
        self.step = self.t.float() + 1
        self.proj = F.one_hot(self.t.clamp_max(48), 49).T.float()[:48]

    def forward(self, x, phase):
        b, c, _ = x.shape
        tab = self.tab + self.P
        old = tab[(phase[:, None] + self.ix) % len(tab)].transpose(1, 2)
        future = tab[(phase[:, None] + self.t) % len(tab)].transpose(1, 2)
        r = x - old
        v, m = torch.var_mean(r, -1, correction=0, keepdim=True)
        s = (v + 0.009).sqrt()
        z = (r - m) / s
        env = self.msg(z)
        net = self.G @ env
        mean = env.mean(1, True).expand(-1, c, -1)
        last = r[..., -3:].mean(-1, True)
        drift = last - m
        local = r[..., -12:].mean(-1, True)
        near = self.G @ drift
        cov = ((x - x.mean(-1, True)) * (old - old.mean(-1, True))).mean(-1, True)
        stats = torch.cat(
            [
                m,
                s.log(),
                drift,
                near,
                self.G @ m,
                local - m,
                old.mean(-1, True),
                x.mean(-1, True),
                old.std(-1, keepdim=True),
                x.std(-1, keepdim=True),
                cov,
                old[..., -1:],
            ],
            -1,
        )
        y = self.obs(
            torch.cat(
                [z, r.clamp(-4, 4), old, net, mean, self.C.expand(b, -1, -1), stats.clamp(-4, 4)],
                -1,
            )
        )
        u = self.norm(
            y + self.control(y).sigmoid() * (self.near(self.G @ y) + self.unify(y.mean(1, True)))
        )
        rel = self.f(u)
        delta = rel[..., :48] @ self.proj
        a, beta, ctx = rel[..., 48:].split([24, 24, 8], -1)
        p = self.bridge(u).tanh()
        # Level transport relaxes toward the global population with rate predicted at observation time.
        fast = torch.exp(-self.step / (14 + 12 * p[..., 0:1]))
        slow = torch.exp(-self.step / (190 + 165 * p[..., 1:2]))
        hold = m + 0.35 * (self.G @ m - m) * p[..., 2:3] * (1 - slow) + 0.25 * p[..., 3:4] * m
        gain = (0.28 + 0.33 * p[..., 4:5]) * fast + 0.13 * p[..., 5:6] * slow
        level = hold + drift * gain + 0.31 * p[..., 6:7] * near * fast
        dec = self.param(self.dropout(u))
        output = (
            future
            + level
            + s * (0.34 * delta + 0.21 * ctx[..., 0:1] + 0.25 * ctx[..., 1:2] * slow)
        )
        if self.daily:
            i = self.t % 24
            day = r.unflatten(-1, (4, 24)).mean(2) - m
            ds = (0.52 + 0.36 * p[..., 7:8]) * day[..., i]
            wave = (0.4 + 0.6 * slow) * ds + 0.25 * s * (a[..., i] + beta[..., i] * slow)
            f, g = dec.chunk(2, -1)
            adaptive = 0.25 * (s + 0.25) * (f[..., self.t % 168] + g[..., self.t % 168] * slow)
            output = output + wave + adaptive
        else:
            output = output + 0.36 * dec + 0.17 * fast * drift
        return output + 0.25 * p[..., 8:9] * (future - old.mean(-1, True))


class Diurnal(nn.Module):
    def __init__(self, n, tab, G):
        super().__init__()
        self.n = n
        self.dev = tab.device
        self.register_buffer("tab", tab)
        self.register_buffer("G", G)
        self.adjust = nn.Parameter(torch.zeros_like(tab))
        self.ident = nn.Parameter(0.03 * torch.randn(tab.size(1), 12))
        self.encoder = nn.Sequential(
            nn.Linear(96 * 3 + 12 + 12, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 80),
        )
        self.share = nn.Linear(80, 24)
        self.query = nn.Sequential(nn.Linear(80 + 2 * 24, 96), nn.GELU(), nn.Linear(96, 64))
        self.drivers = nn.Linear(64, 24)
        self.modes = nn.Linear(64, 12)
        self.event = nn.Sequential(
            nn.Linear(24 * 4 + 64 + 8, 72), nn.GELU(), nn.Dropout(0.065), nn.Linear(72, 36)
        )
        self.slope = nn.Linear(64, 48)
        self.norm = nn.LayerNorm(64)
        for l in (self.modes, self.event[-1], self.slope, self.drivers):
            nn.init.zeros_(l.weight)
            nn.init.zeros_(l.bias)

    def resize(self, h):
        self.t = torch.arange(h, device=self.dev)
        self.l = torch.arange(-96, 0, device=self.dev)
        self.w = torch.arange(168, device=self.dev)
        self.age = self.t.float() + 1
        self.day = torch.arange(7, device=self.dev).float()
        self.ids = self.t % 168

    def forward(self, x, phase):
        b, c, _ = x.shape
        tab = self.tab + self.adjust
        old = tab[(phase[:, None] + self.l) % 168].transpose(1, 2)
        f = tab[(phase[:, None] + self.w) % 168].transpose(1, 2)
        r = x - old
        var, m = torch.var_mean(r, -1, keepdim=True, correction=0)
        sig = (var + 0.008).sqrt()
        sigx = (x.var(-1, keepdim=True, correction=0) + 0.015).sqrt()
        z = (r - m) / sig
        dz = r[..., -6:].mean(-1, True) - m
        off = old.mean(-1, True)
        amp = ((x - x.mean(-1, True)) * (old - off)).mean(-1, True) / (
            old.var(-1, keepdim=True, correction=0) + 0.1
        )
        stats = torch.cat(
            [
                m,
                sig.log(),
                x.mean(-1, True),
                sigx.log(),
                off,
                dz,
                amp,
                x[..., -1:],
                self.G @ m,
                self.G @ dz,
                old[..., -1:],
                sigx / sig,
            ],
            -1,
        )
        h = self.encoder(
            torch.cat(
                [
                    z,
                    (x - x.mean(-1, True)) / sigx,
                    old,
                    self.ident.expand(b, -1, -1),
                    stats.clamp(-4, 4),
                ],
                -1,
            )
        )
        u = self.share(h)
        ctx = self.norm(
            self.query(torch.cat([h, self.G @ u, u.mean(1, True).expand(-1, c, -1)], -1))
        )
        theta = self.modes(ctx).tanh()
        # A target-day compatibility distribution calculated from the pre-transition state only.
        f7 = f.unflatten(-1, (7, 24))
        r4 = z.unflatten(-1, (4, 24))
        old4 = old.unflatten(-1, (4, 24))
        d = f7 @ old4.transpose(-1, -2) * 2 - old4.square().sum(-1).unsqueeze(-2)
        d = d / (old.var(-1, correction=0, keepdim=True).unsqueeze(-1) * 12 + 1.0)
        att = torch.softmax(d, dim=-1)
        profile = att @ r4
        same = r4.mean(-2, True).expand_as(profile)
        extra = torch.stack(
            [
                f7.mean(-1),
                f7.std(-1),
                profile.mean(-1),
                profile.std(-1),
                att.amax(-1),
                att[..., 0],
                att[..., 2],
                att[..., 3],
            ],
            -1,
        )
        y = self.event(
            torch.cat(
                [
                    f7,
                    profile,
                    same,
                    r4[..., 3:4, :].expand_as(profile),
                    ctx.unsqueeze(-2).expand(-1, -1, 7, -1),
                    extra,
                ],
                -1,
            )
        )
        q = y[..., 24:].tanh()
        # Separate gain on local waveform, calendar difference and load adjustment.
        w1 = 0.23 + 0.3 * q[..., 0:1]
        w2 = 0.22 + 0.28 * q[..., 1:2]
        wave = y[..., :24] * 0.38 + w1 * profile + w2 * same
        calendar = (f7 - off.unsqueeze(-1)) * 0.36 * q[..., 2:3]
        event = (0.22 * q[..., 3:4] * m.unsqueeze(-1) + calendar).flatten(-2)[..., self.ids]
        delta = wave.flatten(-2)[..., self.ids] + 0.19 * self.drivers(ctx)[..., self.t % 24]
        fast = torch.exp(-self.age / (12.0 + 10 * theta[..., 0:1]))
        slow = torch.exp(-self.age / (220.0 + 200 * theta[..., 1:2]))
        a = (0.17 + 0.16 * theta[..., 2:3]) * (1 - slow)
        center = (
            m + 0.2 * m * theta[..., 3:4] + 0.25 * sig * theta[..., 4:5] + a * ((self.G @ m) - m)
        )
        drift = (0.32 + 0.25 * theta[..., 5:6]) * fast * dz + 0.17 * theta[..., 6:7] * (
            self.G @ dz
        ) * fast
        transient = self.slope(ctx)[..., self.t.clamp_max(47)] * torch.exp(-self.age / 25.0)
        return (
            center
            + drift
            + f[..., self.ids]
            + event
            + sig * ((0.72 + 0.28 * slow) * delta + 0.32 * transient)
        )


class Response(nn.Module):
    def __init__(self, n, tab):
        super().__init__()
        self.n = n
        self.register_buffer("tab", tab)
        self.wide = wide(n)
        self.dev = tab.device
        self.day = PER[n]
        self.diurnal = n in ["Traffic", "Electricity"]
        self.id = nn.Parameter(0.02 * torch.randn(tab.shape[1], 6))
        self.drop = nn.Dropout(0.08 if self.wide else 0.25)
        self.encode = nn.Linear(96 + 96 + 24 + 16, 96)
        self.effect = nn.Sequential(
            nn.LayerNorm(96),
            nn.SiLU(),
            self.drop,
            nn.Linear(96, 96),
            nn.SiLU(),
            self.drop,
            nn.Linear(96, 96),
        )
        self.flow = nn.Linear(96, 96)
        self.rate = nn.Linear(96, 16)
        self.norm = nn.LayerNorm(96)
        self.embed = nn.Linear(96, 48)
        self.field = nn.Linear(96, 3 * 48)
        self.period = min(168 if self.diurnal else self.day, 144) if not self.diurnal else 168
        self.cycle = nn.Linear(96, 2 * self.period)
        for l in [self.rate, self.field, self.cycle]:
            nn.init.zeros_(l.bias)
            nn.init.zeros_(l.weight)

    def resize(self, H):
        self.t = torch.arange(H, device=self.dev)
        self.age = self.t.float() + 1
        self.lag = torch.arange(-96, 0, device=self.dev)
        tau = torch.logspace(-0.25, 3.0, 16, device=self.dev)
        self.poles = torch.exp(-self.age / tau[:, None])
        self.short = F.one_hot(self.t.clamp_max(48), 49).T.float()[:48]
        self.chunk = self.t % self.period

    def forward(self, x, p):
        b, c, _ = x.shape
        if self.wide:
            old = self.tab[(p[:, None] + self.lag) % len(self.tab)].transpose(1, 2)
            future = self.tab[(p[:, None] + self.t) % len(self.tab)].transpose(1, 2)
            r = x - old
        else:
            old = x * 0
            r = x
            future = 0.0
        v, m = torch.var_mean(r, -1, correction=0, keepdim=True)
        sigma = (v + 0.01).sqrt()
        z = (r - m) / sigma
        short = z.unflatten(-1, (8, 12)).mean(-1)
        delta = z[..., -4:].mean(-1, True) - z[..., -24:].mean(-1, True)
        season = old if self.wide else torch.diff(z, dim=2, prepend=z[..., :1])
        # Innovations and local cycle are represented with offset invariance.
        a = self.encode(
            torch.cat(
                [
                    z,
                    season,
                    z.unflatten(-1, (24, 4)).mean(-1),
                    short,
                    delta,
                    sigma.log().clamp(-2, 2),
                    self.id.expand(b, -1, -1),
                ],
                -1,
            )
        )
        u = a + self.effect(a)
        e = F.normalize(self.embed(u), dim=-1)
        W = torch.softmax(3 * (e @ e.transpose(1, 2)), 2)
        z0 = self.norm(u + 0.35 * self.flow(W @ u))
        hazard = self.rate(z0).tanh()
        slow = torch.exp(-self.age / (216.0 + 192 * hazard[..., 0:1]))
        fast = torch.exp(-self.age / (21.0 + 18 * hazard[..., 1:2]))
        level = m + sigma * (
            (0.17 + 0.16 * hazard[..., 2:3]) * delta * fast
            + 0.24 * hazard[..., 3:4]
            + 0.2 * hazard[..., 4:5] * slow
        )
        q = self.field(z0)
        near = q[..., :48] @ self.short
        pole = q[..., 48:64] @ self.poles
        a1, a2 = self.cycle(z0).chunk(2, -1)
        y = (
            level
            + future
            + sigma
            * (
                0.3 * near
                + 0.125 * pole
                + 0.22 * (a1[..., self.chunk] + a2[..., self.chunk] * slow)
            )
        )
        if self.day == 24:
            persistent = (r - m).unflatten(-1, (4, 24)).mean(2)[..., self.t % 24]
            y = y + (0.5 + 0.38 * hazard[..., 5:6]) * (0.65 + 0.35 * slow) * persistent
        if self.wide:
            y = (
                y
                + 0.28 * hazard[..., 6:7] * (future - old.mean(-1, True))
                + 0.2 * hazard[..., 7:8] * m
            )
        return y
