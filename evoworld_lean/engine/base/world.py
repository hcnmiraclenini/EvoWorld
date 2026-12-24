"""世界模型主干。状态基按预测距离并行计算，无需真实未来观测。"""

import torch.nn.functional as fn
import math
from torch import nn
import torch
from .features import PER, timebank, response, update_x


def powers(poles, h, device, serial=False):
    dev = device
    p = torch.tensor(poles, dtype=torch.float64, device=dev)
    step = torch.polar(p[:, 0], p[:, 1])
    if serial:
        z = p[:, 2].to(step.dtype)
        out = []
        for _ in range(h):
            out.append(z)
            z = step * z
        z = torch.stack(out)
    else:
        t = torch.arange(h, device=dev, dtype=p.dtype)[:, None]
        z = torch.polar(p[:, 2] * torch.exp(t * p[:, 0].log()), t * p[:, 1])
    return torch.cat([z.real, z.imag[:, p[:, 1] != 0]], 1)


class Scene:
    def inputs(self, i, H):
        dev = self.x.device
        ix = i[:, None] + self.lag
        phase = self.idx[i]
        pi = (phase[:, None] + self.lag) % len(self.tab)
        a = self.x[ix].transpose(1, 2).contiguous()
        r = a - self.tab[pi].transpose(1, 2)
        b = (self.neigh[ix] - self.nt[pi]).transpose(1, 2)
        size = (len(i), self.c, -1)
        v, m = torch.var_mean(r, -1, correction=0, keepdim=True)
        s = (v + 0.007).sqrt()
        z = (r - m) / s
        bv, bm = torch.var_mean(b, -1, correction=0, keepdim=True)
        bn = (b - bm) / (bv + 0.007).sqrt()
        S = torch.cat([z @ self.bank, (z @ self.iv).square().sum(-1, True)], -1).clamp(-5, 5)
        aux = response(update_x(a.flatten(0, 1), self.ks), self.W).reshape(*size)
        l = z.unflatten(-1, (-1, 4)).mean(-1)
        short = torch.cat(
            [
                z[:, :, -1:],
                l[:, :, -1:],
                l[:, :, -3:].mean(-1, True),
                l[:, :, -6:].mean(-1, True),
            ],
            -1,
        )
        recent = 0.4 * r[:, :, -1:] + 0.6 * r[:, :, -4:].mean(-1, True)
        if self.wide:
            h = (a - a.mean(-1, True)) / (a.var(-1, correction=0, keepdim=True) + 0.005).sqrt()
            extra = torch.cat([m, s, recent, a[:, :, -1:]], -1).clamp(-3, 3)
            base = 0.45 * m + 0.25 * recent
            scale = 0.55 + 0.45 * s.clamp_max(3)
        else:
            h = bn * 0.5
            extra = short
            base = m
            scale = s
        x = torch.cat([z, h, bn.unflatten(-1, (-1, 4)).mean(-1), S, extra], -1)
        offset = (
            self.tab[(phase[:, None] + torch.arange(H, device=dev)) % len(self.tab)].transpose(
                1, 2
            )
            if self.wide
            else 0.0
        )
        return x, aux, short, base, scale, (recent - m), offset


class WorldModel(nn.Module):
    """编码隐状态，推演衰减、冲击、通道交换和非线性相位，读出多步轨迹。"""

    def __init__(self, d):
        super().__init__()
        self.wide = d.wide
        self.n = d.n
        self.h = d.h
        self.kind = d.kind
        self.tau = d.tau
        self.P = d.P
        self.K = d.K
        self.U = d.U
        self.G = d.G
        p = 0.12 if d.wide or d.n == "Weather" else 0.28
        w = 128
        self.id = nn.Parameter(torch.randn(d.c, 8) * 0.03)
        self.lvl = nn.Parameter(torch.zeros(d.c, 1))
        self.input = nn.Linear(254 + 8 + 32, w)
        self.net = nn.Sequential(
            nn.LayerNorm(w),
            nn.GELU(),
            nn.Dropout(p),
            nn.Linear(w, w),
            nn.GELU(),
            nn.Dropout(p),
            nn.Linear(w, w),
        )
        self.norm = nn.LayerNorm(w)
        self.msg = nn.Linear(w, w, bias=False)
        self.value = nn.Linear(w, 32)
        self.write = nn.Linear(32, w, bias=False)
        self.level = nn.Linear(w, 1)
        self.c = nn.Linear(w, d.h if d.dyn else len(d.K))
        self.dyn = d.dyn
        self.d = nn.Linear(w, len(d.K))
        self.send = nn.Linear(w, 2)
        self.receive = nn.Linear(w, 2)
        # Sounding the persistence of a recent update, with a separate level and wave state.
        self.motion = nn.Linear(w, 12)
        self.feedback = nn.Linear(w, 6)
        self.value_gate = nn.Linear(32, 6, bias=False)
        # Per-trajectory initial retention factors for all recurrent modes.
        # The gain state interacts with the latent content before any forecast is made.
        self.storage = nn.Linear(w + 32, len(d.K))
        self.drift = nn.Linear(w + 32, 8)
        self.drive = nn.Linear(w, 8)
        nn.init.zeros_(self.drive.weight)
        nn.init.zeros_(self.drive.bias)
        self.dp = nn.Dropout(p * 0.35)
        for layer in [self.level, self.c, self.d, self.send, self.motion]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.set_h(d.h)
        self.turn = nn.Linear(w, 48)
        self.pulse = nn.Linear(36, 14, bias=False)
        nn.init.zeros_(self.pulse.weight)
        self.Lhist = d.L
        self.day = PER[d.n]
        periods = [
            [1008.0, 720.0, 480.0, 280.0, 172.0, 106.0],
            [336.0, 196.0, 140.0, 96.0, self.day, 68.0],
            [self.day, self.day / 2.0, 168.0, 96.0, 48.0, 32.0],
        ]
        self.register_buffer("omega", 2 * math.pi * 12 / torch.tensor(periods))
        self.register_buffer("time", torch.arange(1, 1 + d.h // 12).float()[None, None, :, None])

    def set_h(self, H):
        dev = self.K.device
        self.H = H
        if hasattr(self, "time"):
            self.time = torch.arange(1, 1 + H // 12, device=self.time.device).float()[
                None, None, :, None
            ]
        self.B = (self.K.double() @ powers(self.P, H, dev).T).float().contiguous()
        t = torch.arange(H, device=dev).float()
        self.dec = timebank(t, self.tau)
        self.life = torch.tensor(
            [1.0, 4.0, self.tau / 4, self.tau, 4 * self.tau, 144.0], device=dev
        )
        self.decays = torch.exp(-t / self.life[:, None])
        self.longlife = torch.tensor(
            [0.75, 2.0, 6.0, 14.0, self.tau, 3 * self.tau, 256.0, 1200.0], device=dev
        )
        self.hold = torch.exp(-t / self.longlife[:, None])
        self.delta = (1 - self.decays) * self.decays
        # triangular exchange: v[t+1]=r*v[t], a[t+1]=s*a[t]+(s-r)*P v[t]
        self.L = torch.tensor([[0.5, 6.0], [self.tau / 3, self.tau * 3]], device=dev)
        self.exchange = torch.exp(-t / self.L[:, 1:]) - torch.exp(-t / self.L[:, :1])

    def observe(self, inp):
        x, aux, short, m, s, delta, offset = inp
        q = (aux * 6).tanh()
        a = self.input(torch.cat([self.dp(x), self.id.expand(len(x), -1, -1), q], -1))
        a = a + 0.13 * self.msg(self.G @ a if not self.wide else a.mean(1, True))
        z = self.norm(a + self.net(a))
        update = self.value(z)
        # Same differentiable gain state and write for C/D. The target is a frozen function of history.
        u = q + 0.25 * update.tanh() if self.kind != "none" else q
        z = z + 0.22 * self.write(u * short.repeat_interleave(8, -1).clamp(-2, 2))
        b = m + delta * (self.lvl.sigmoid() if not self.wide else 0.1 * self.lvl.tanh())
        level = b + s * 0.32 * self.level(z)
        return z, level, s, offset, update, u

    def rotate(self, z, off=False, serial=False):
        # A triangular set of nonlinear oscillators; one transition per 12 samples.
        q = self.turn(z).view(*z.shape[:-1], 8, 6).tanh()
        a, b, c = (math.pi * q[..., :3, :]).unbind(-2)
        A, B, C = (self.omega + 0.035 * q[..., 3:6, :]).unbind(-2)
        k = 0.20 + 0.13 * q[..., 6, :]
        r = 0.29 + 0.18 * q[..., 7, :]
        if off:
            k = 0 * k
            r = 0 * r
        u0 = torch.cat([a, b, c], -1)
        if serial:
            vals = []
            for _ in range(self.H // 12):
                a = a + A
                b = b + B + k * torch.tanh(1.5 * a.sin())
                c = c + C + r * torch.tanh(b.sin() + 0.5 * a.cos())
                vals.append(torch.cat([a, b, c], -1))
            u = torch.stack(vals, -2)
        else:
            t = self.time
            a = a.unsqueeze(2) + A.unsqueeze(2) * t
            b = (
                b.unsqueeze(2)
                + B.unsqueeze(2) * t
                + k.unsqueeze(2) * torch.tanh(1.5 * a.sin()).cumsum(2)
            )
            c = (
                c.unsqueeze(2)
                + C.unsqueeze(2) * t
                + r.unsqueeze(2) * torch.tanh(b.sin() + 0.5 * a.cos()).cumsum(2)
            )
            u = torch.cat([a, b, c], -1)
        w = self.pulse(torch.cat([u.cos(), u.sin()], -1)).tanh()
        w0 = self.pulse(torch.cat([u0.cos(), u0.sin()], -1)).tanh()
        wave = w[..., :12]
        flux = w[..., 12:13]
        diff = flux - torch.cat([w0[:, :, None, 12:13], flux[:, :, :-1]], 2)
        return ((0.14 + 0.06 * w[..., 13:]) * (wave - wave.mean(-1, True)) + 0.12 * diff).flatten(
            2
        )

    def forward(self, inp, compare=False, off=False, serial=False):
        # The readout combines state coordinates before forecasting. No previous model is used.
        z, level, s, offset, update, u = self.observe(inp)
        state = torch.cat([z, u], -1)
        a = self.d(z) * (1 + 0.75 * torch.tanh(self.storage(state)))
        slowvel = self.drive(z) * self.drift(state).tanh()
        g = (self.feedback(z) + self.value_gate(u)).sigmoid()
        speed, jump = self.motion(z).chunk(2, -1)
        v = self.send(z)
        gate = self.receive(z).sigmoid() * (0.5 + g[..., :2])
        exchange = (self.U @ (self.U.T @ v)) * gate
        y = (
            a @ self.B
            + 0.22 * (slowvel @ self.hold)
            + 0.38 * ((speed * g) @ self.decays + (jump * (1 - g)) @ self.delta)
            + 0.23 * (exchange @ self.exchange)
        )
        y = y + self.rotate(z, off=off, serial=serial)
        d = level + offset + s * y
        if not compare:
            return d
        c = level + offset + s * (self.c(z) if self.dyn else self.c(z) @ self.B)
        aux = fn.smooth_l1_loss(update, (inp[1] * 6).tanh(), beta=0.3)
        return c, d, aux


class Restored(WorldModel):
    # D-style dynamics with only the level, spectral, transient and exchange terms.
    def rotate(self, z, off=False, serial=False):
        return 0.0


def stabilize(net, limit=336):
    # Preserve the entire learned prefix. Same linear projection in the two decoders.
    if net.H <= limit:
        return
    b = net.B
    period = 168 if net.n in ["Traffic", "Electricity"] else PER[net.n]
    t = torch.arange(limit, net.H, device=b.device)
    ids = limit - period + (t - limit) % period
    anchor = 0.75 * b[:, ids] + 0.25 * b[:, ids - period]
    delta = b[:, limit:] - anchor
    # Unobserved basis directions have low confidence. Stable for any requested horizon.
    radius = 0.22
    gain = (1 + delta.square().sum(0, True) / radius**2).reciprocal().square()
    net.B = torch.cat([b[:, :limit], anchor + gain * delta], 1)
    assert torch.equal(b[:, :limit], net.B[:, :limit])
