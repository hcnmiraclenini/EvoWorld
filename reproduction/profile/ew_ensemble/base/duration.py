"""用于 12 步分块的持续时间修正和共同变化估计。"""

from torch import nn
import torch


class Duration(nn.Module):
    def __init__(self, h, kind="zero"):
        super().__init__()
        self.h = h
        self.k = k = h // 12
        self.kind = kind
        self.features = nn.Sequential(nn.Linear(24, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU())
        self.param = nn.Linear(24, 12)
        self.one = nn.Linear(24, k * 2)
        for l in [self.param, self.one]:
            nn.init.normal_(l.weight, std=0.012)
            nn.init.zeros_(l.bias)
        self.register_buffer("time", torch.arange(1, k + 1).float()[None])

    def forward(self, x, a, serial=False):
        f = self.features(x)
        q = self.param(f)
        u, near, glob, du, trend, nd, s = a.split(1, -1)
        if self.kind == "zero":
            d = u
        elif self.kind == "anchor":
            w = torch.softmax(q[..., 7:10], -1)
            d = u - w[..., 1:2] * near - w[..., 2:3] * glob
        else:
            raise ValueError(self.kind)
        split = torch.softmax(torch.cat([q[..., :1] + 2.9, q[..., 1:3]], -1), -1)
        vs, vf = split[..., 1:2] * d, split[..., 2:3] * d
        # Positive hazard per 12 steps. The fast part is controlled by the slow trajectory.
        t = self.time
        slow = 0.002 + 0.125 * torch.sigmoid(q[..., 3:4] - 1.5)
        fast = 0.02 + 0.68 * torch.sigmoid(q[..., 4:5] - 1.0)
        beta = 0.9 * torch.tanh(q[..., 5:6] + 0.5)
        ctx = torch.tanh(q[..., 6:7] + d * 0.6)
        if not serial:
            surv = torch.exp(-slow * t)
            extra = fast * (1 + beta * ctx * surv)
            sf = surv * torch.exp(-extra.cumsum(-1))
        else:
            sr = fr = torch.ones_like(d)
            u1 = []
            u2 = []
            for _ in range(self.k):
                sr = sr * torch.exp(-slow)
                fr = fr * torch.exp(-slow - fast * (1 + beta * ctx * sr))
                u1.append(sr)
                u2.append(fr)
            surv = torch.cat(u1, -1)
            sf = torch.cat(u2, -1)
        rr = vs * (surv - 1) + vf * (sf - 1)
        # Matched initial decomposition, independent forecasts of retention for each block.
        if not hasattr(self, "one"):
            return rr
        o1, o2 = self.one(f).chunk(2, -1)
        sc = torch.exp(-t * slow * (1 + 0.75 * o1.tanh()))
        fc = sc * torch.exp(-t * fast * (1 + 0.75 * o2.tanh()))
        direct = vs * (sc - 1) + vf * (fc - 1)
        return torch.stack([direct, rr], -2)


class Offset(nn.Module):
    def __init__(self, h, kind):
        super().__init__()
        self.kind = kind
        self.k = k = h // 12
        self.features = nn.Sequential(nn.Linear(24, 24), nn.SiLU(), nn.Linear(24, 20), nn.SiLU())
        self.param = nn.Linear(20, 15)
        self.one = nn.Linear(20, k * 3)
        for l in [self.param, self.one]:
            nn.init.normal_(l.weight, std=0.015)
            nn.init.zeros_(l.bias)
        self.register_buffer("time", torch.arange(1, k + 1).float()[None])

    def forward(self, x, a, serial=False):
        f = self.features(x)
        q = self.param(f)
        u, near, glob, du, trend, nd, s = a.split(1, -1)
        # Local shifts are relative to the frozen history level; common movements can persist.
        clipped = 1.5 * torch.tanh(u / 1.5)
        if self.kind == "local":
            off = 0.08 * clipped
            shock = 0.3 * torch.tanh(du * 1.8)
        elif self.kind == "scale":
            off = 0.16 * torch.tanh(u / (s + 0.5)) * s.clamp_max(1.0)
            shock = 0.26 * torch.tanh((u - near) * 1.5)
        else:
            raise ValueError(self.kind)
        m = torch.tanh(q[..., 0:1]) * off + torch.tanh(q[..., 1:2]) * shock
        r = torch.tanh(q[..., 2:3]) * 0.12 * torch.tanh(du - nd) + torch.tanh(
            q[..., 3:4]
        ) * 0.14 * torch.tanh(trend)
        # Initial persistent, slow and fast modes. The transient gets a signed initial velocity.
        keep = torch.sigmoid(q[..., 4:5])
        slow = 0.002 + 0.125 * torch.sigmoid(q[..., 5:6] - 1.5)
        fast = 0.03 + 0.8 * torch.sigmoid(q[..., 6:7] - 0.8)
        beta = 0.9 * torch.tanh(q[..., 7:8] + 0.55)
        ctx = torch.tanh(q[..., 8:9] + u * 0.8 + nd)
        final = 0.1 * torch.tanh(q[..., 9:10]) * torch.tanh(near - u) + 0.075 * torch.tanh(
            q[..., 10:11]
        ) * torch.tanh(glob - u)
        # explicit level offset introduced cautiously and scaled by local agreement
        final = final - 0.05 * clipped * torch.sigmoid(q[..., 11:12]) / (1 + (u - near).abs())
        velocity = 0.16 * torch.tanh(q[..., 12:13]) * torch.tanh(nd) + 0.18 * torch.tanh(
            q[..., 13:14]
        ) * torch.tanh(x[..., 14:15] - x[..., 13:14])
        t = self.time
        if not serial:
            ls = torch.exp(-slow * t)
            lf = ls * torch.exp(-(fast * (1 + beta * ctx * ls)).cumsum(-1))
        else:
            sr = fr = torch.ones_like(u)
            s1 = []
            s2 = []
            for j in range(self.k):
                sr = sr * torch.exp(-slow)
                fr = fr * torch.exp(-slow - fast * (1 + beta * ctx * sr))
                s1.append(sr)
                s2.append(fr)
            ls = torch.cat(s1, -1)
            lf = torch.cat(s2, -1)

        def decode(a, b, v):
            return m * (keep + (1 - keep) * a) + r * b + v * (a - b) + final * (1 - a)

        recur = decode(ls, lf, velocity)
        if not hasattr(self, "one"):
            return recur
        o1, o2, o3 = self.one(f).chunk(3, -1)
        ds = torch.exp(-t * slow * (1 + 0.75 * o1.tanh()))
        df = ds * torch.exp(-t * fast * (1 + 0.75 * o2.tanh()))
        direct = decode(ds, df, velocity * (1 + 0.25 * o3.tanh()))
        return torch.stack([direct, recur], -2)


class Agreement(nn.Module):
    def __init__(self, h, kind):
        super().__init__()
        self.k = k = h // 12
        self.kind = kind
        self.features = nn.Sequential(nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU())
        self.param = nn.Linear(16, 14)
        self.one = nn.Linear(16, k * 2)
        for l in [self.one, self.param]:
            nn.init.normal_(l.weight, std=0.02)
            nn.init.zeros_(l.bias)
        self.register_buffer("time", torch.arange(1, k + 1).float()[None])

    def forward(self, x, a, serial=False):
        u, near, glob, du, trend, nd, s = a.split(1, -1)
        q = self.features(x)
        w = self.param(q).tanh()
        agree = torch.sigmoid(6 * du * nd / (s * s + 0.15) - 0.6)
        local = torch.tanh(du * 2) * agree
        ref = torch.tanh((u - near) / (s + 0.4))
        delta = torch.tanh(nd * 2)
        # Cautious cross-channel adjustment, no unbounded response to outlying sensors.
        if self.kind == "sync":
            shift = (0.055 + 0.08 * w[..., 0:1]) * local + 0.035 * w[..., 1:2] * delta
            push = (0.02 + 0.055 * w[..., 2:3]) * torch.tanh(2 * trend) * agree
            long = 0.035 * w[..., 3:4] * torch.tanh(near - glob)
        else:
            shift = 0.04 * w[..., 0:1] * delta + 0.04 * w[..., 1:2] * ref
            push = 0.04 * w[..., 2:3] * torch.tanh(du - nd)
            long = -0.09 * (1 + 0.55 * w[..., 3:4]) * ref * s.clamp(max=1.5)
        bias = 0.035 * w[..., 4:5] * torch.tanh(near) * agree
        slow = 0.005 + 0.04 * (1 + w[..., 5:6])
        fast = 0.08 + 0.26 * (1 + w[..., 6:7])
        ctx = 0.7 * torch.tanh(0.7 + w[..., 7:8]) * torch.tanh(du + nd + w[..., 8:9])
        g = 0.5 + 0.45 * w[..., 9:10]
        t = self.time
        if not serial:
            ls = torch.exp(-slow * t)
            lf = ls * torch.exp(-(fast * (1 + ls * ctx)).cumsum(-1))
        else:
            a1 = a2 = torch.ones_like(u)
            s1 = []
            s2 = []
            for _ in range(self.k):
                a1 = a1 * torch.exp(-slow)
                a2 = a2 * torch.exp(-slow - fast * (1 + a1 * ctx))
                s1.append(a1)
                s2.append(a2)
            ls = torch.cat(s1, -1)
            lf = torch.cat(s2, -1)

        def curve(s, f):
            return shift * ((1 - g) * s + g * f) + push * (s - f) + long * (1 - s) + bias * s

        r = curve(ls, lf)
        if not hasattr(self, "one"):
            return r
        o1, o2 = self.one(q).tanh().chunk(2, -1)
        cs = torch.exp(-t * slow * (1 + 0.6 * o1))
        cf = cs * torch.exp(-t * fast * (1 + 0.6 * o2))
        return torch.stack([curve(cs, cf), r], -2)


def step_size(net, level, h):
    assert h % 12 == 0
    net.set_h(h)
    level.k = h // 12
    level.time = torch.arange(1, h // 12 + 1, device=level.time.device).float()[None]
    # Direct head has a bank of block coefficients. Terminal boundary value is held
    # past training support, never fitted on extrapolation targets.
    if not hasattr(level, "orig_one"):
        object.__setattr__(level, "orig_one", level.one)
    orig = level.orig_one
    cols = 3 if isinstance(level, Offset) else 2
    blocks = orig.weight.shape[0] // cols
    if blocks == h // 12:
        level.one = orig
    else:
        idx = torch.arange(h // 12, device=orig.weight.device).clamp_max(blocks - 1)
        ids = (
            idx[None, :] + blocks * torch.arange(cols, device=orig.weight.device)[:, None]
        ).flatten()
        layer = nn.Linear(orig.in_features, len(ids), device=orig.weight.device)
        with torch.no_grad():
            layer.weight.copy_(orig.weight[ids])
            layer.bias.copy_(orig.bias[ids])
        level.one = layer
