"""Long context, phase, absolute and reliability predictors."""

import math
import torch
from torch import nn

arms = ["Square", "Absolute", "Phase"]


def pairs(d, t, c):
    lag = torch.arange(-d.L, 0, device=t.device)
    u = d.x[c[:, None], t[:, None] + lag]
    return u


def ref(d, t, c, lead, per, k=5):
    # Newest sample having the target's phase, strictly preceding origin.
    idx = t[:, None] + lead.remainder(per) - per
    return torch.stack(
        [d.x[c[:, None], idx - min(j, (d.nw if per == d.week else 5) - 1) * per] for j in range(k)],
        -1,
    )


class Direct(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.id = nn.Embedding(d.c, 12)
        self.dropout = nn.Dropout(0.15)
        self.input = nn.Linear(d.L + 16, 160)
        self.block = nn.Sequential(
            nn.LayerNorm(160),
            nn.GELU(),
            nn.Dropout(0.22),
            nn.Linear(160, 160),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.head = nn.Linear(160, d.h)
        self.linear = nn.Linear(d.L, d.h, bias=False)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("ix", torch.arange(d.h) % d.week)

    def forward(self, d, u, c):
        var, m = torch.var_mean(u, -1, keepdim=True, correction=0)
        scale = (var + 0.012).sqrt()
        x = ((u - m) / scale).clamp(-7, 7)
        mean = x[:, -96:].mean(-1, True)
        s = x[:, -96:].std(-1, keepdim=True)
        f = torch.cat((self.dropout(x), self.id(c), mean, s, m.clamp(-4, 4), scale.log()), 1)
        z = self.input(f)
        y = self.head(self.block(z)) + 0.18 * self.linear(self.dropout(x))
        a = x[:, self.ix - d.week]
        b = x[:, self.ix - (2 * d.week if d.L >= 2 * d.week else d.week)]
        prior = 0.25 * (a + b) + 0.30 * mean + 0.20 * x[:, -4:].mean(-1, True)
        return m + scale * (y + prior)


class Phase(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.emb = nn.Embedding(d.c, 6)
        self.fc = nn.Linear(6 + 10, 24)
        self.slot = nn.Linear(15, 24)
        self.body = nn.Sequential(nn.SiLU(), nn.Linear(24, 24), nn.SiLU(), nn.Linear(24, 1))
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, d, u, c, t, lead):
        var, m = torch.var_mean(u, -1, keepdim=True, correction=0)
        sc = (var + 0.015).sqrt()
        x = ((u - m) / sc).clamp(-7, 7)
        z = x[:, -96:]
        near = z.mean(-1, True)
        f = torch.cat(
            [
                self.emb(c),
                near,
                z.std(-1, keepdim=True),
                z[:, -1:],
                z[:, -4:].mean(-1, True),
                z[:, -24:].mean(-1, True),
                z[:, -12:].std(-1, keepdim=True),
                x[:, -d.day :].mean(-1, True),
                x[:, -d.week :].mean(-1, True),
                sc.log(),
                m.clamp(-4, 4),
            ],
            1,
        )
        a = ((ref(d, t, c, lead, d.day) - m[:, :, None]) / sc[:, :, None]).clamp(-8, 8)
        b = ((ref(d, t, c, lead, d.week) - m[:, :, None]) / sc[:, :, None]).clamp(-8, 8)
        ta = a.mean(-1)
        tb = b.mean(-1)
        r = torch.cat(
            [
                a,
                b,
                torch.stack(
                    [
                        ta,
                        tb,
                        a.median(-1).values,
                        b.median(-1).values,
                        (torch.log1p(lead) / math.log(721)).expand_as(ta),
                    ],
                    2,
                ),
            ],
            2,
        )
        delta = self.body(self.fc(f)[:, None, :] + self.slot(r)).squeeze(-1)
        return m + sc * (0.32 * ta + 0.43 * tb + 0.25 * near + delta)


def candidates(d, i, A, want=None, individual=False):
    want = set(want)
    if "Mixed" in want:
        want.update(["Absolute", "Phase"])
    t = i.repeat_interleave(d.c)
    c = torch.arange(d.c, device=i.device).repeat(len(i))
    lead = torch.arange(d.h, device=i.device)[None, :]
    u = pairs(d, t, c)
    out = {"A": A}
    if want & {"Both", "Day", "Week"}:
        for name, period in [("Day", d.day), ("Week", d.week)]:
            if name in want or "Both" in want:
                out[name] = ref(d, t, c, lead, period).median(-1).values
        if "Both" in want:
            out["Both"] = 0.5 * (out["Day"] + out["Week"])
    if "Recent" in want:
        out["Recent"] = u[:, -96:].median(-1, True).values.expand_as(A)
    if "Mode" in want:
        v, rate = d.modal[c].split(1, 1)
        out["Mode"] = A + torch.where(
            rate >= 0.08, (v - A) * torch.exp(-((v - A) / 0.42).square()), 0.0
        )
    for a in arms:
        if a not in want:
            continue
        v = []
        if a == "Phase":
            chunk = max(1, 90000 // d.h)
            zs = [[] for _ in range(3)]
            for j in range(0, len(t), chunk):
                sl = slice(j, j + chunk)
                for s in range(3):
                    zs[s].append(d.models[a, s](d, u[sl], c[sl], t[sl], lead))
            v = [torch.cat(z) for z in zs]
        else:
            v = [d.models[a, s](d, u, c) for s in range(3)]
        out[a] = sum(v) / 3
        if individual:
            for s in range(3):
                out[a + str(s)] = v[s]
    if "Mixed" in want:
        for s in (["", "0", "1", "2"] if individual else [""]):
            out["Mixed" + s] = (out["Phase" + s] + out["Absolute" + s]) * 0.5
    return out


def part(cur, opt, k, s=""):
    a, cl, w = opt
    if not w:
        return 0.0
    key = a + s if a in arms + ["Mixed"] else a
    delta = (cur[key] - cur["A"]).double().unflatten(-1, (-1, 12))
    if cl:
        delta = delta.clamp(-0.6, 0.6)
    m = delta.mean(-1, True)
    return w * (m if k == 0 else delta - m)


def forecast(cur, rec, a, s):
    if a == "A":
        return cur["A"].double()
    parts = []
    for block in rec:
        u, h = block["start"], block["end"]
        opts = block["rules"][a]["choice"]
        buf = {k: x[:, u:h] for k, x in cur.items()}
        z = buf["A"].double().unflatten(-1, (-1, 12))
        for k in [0, 1]:
            z = z + part(buf, opts[k], k, s)
        parts.append(z.flatten(-2))
    return torch.cat(parts, -1)


class Reliability(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.day = d.day
        self.week = d.week
        self.L = d.L
        self.h = d.h
        self.n = d.h // 12
        self.emb = nn.Embedding(d.c, 10)
        self.body = nn.Sequential(
            nn.Dropout(0.13),
            nn.Linear(96 + d.L // 12 + 20, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.18),
            nn.Linear(96, 96),
            nn.GELU(),
        )
        self.out = nn.Linear(96, self.n * 2 + self.h)
        nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.out.weight)
        self.register_buffer("ix", torch.arange(d.h) % d.day - d.day)
        self.register_buffer("iw", torch.arange(d.h) % d.week - d.week)

    def forward(self, u, c):
        # u is always [t-L,t). Statistics use the current channel only.
        v, m = torch.var_mean(u[:, -96:], 1, correction=0, keepdim=True)
        sc = (v + 0.02).sqrt()
        z = ((u - m) / sc).clamp(-6, 6)
        last = z[:, -96:]
        means = z.view(len(u), -1, 12).mean(2)
        a = z[:, self.ix]
        b = (z[:, self.iw] + z[:, self.ix - self.day] + z[:, self.ix - 2 * self.day]) / 3
        if self.L >= 2 * self.week:
            b = 0.75 * b + 0.25 * z[:, self.iw - self.week]
        aa = z[:, -96 - self.day : -self.day]
        bb = z[:, -96 - self.week : -self.week] if self.L >= self.week + 96 else aa
        stats = torch.cat(
            [
                m,
                sc.log(),
                last[:, -1:],
                last[:, -6:].mean(1, True),
                aa.mean(1, True),
                bb.mean(1, True),
                means.mean(1, True),
                means.std(1, keepdim=True),
                (aa - last).abs().mean(1, True),
                (bb - last).abs().mean(1, True),
            ],
            1,
        )
        x = torch.cat([last, means, stats, self.emb(c)], 1)
        delta, logit = self.out(self.body(x)).split([self.h, 2 * self.n], 1)
        pred = m + sc * (0.3 * b + 0.2 * a + 0.15 * last[:, -6:].mean(1, True) + delta)
        return pred, logit.reshape(-1, 2, self.n), m + sc * a, m + sc * b, sc
