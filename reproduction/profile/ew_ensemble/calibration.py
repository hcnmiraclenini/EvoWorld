"""Apply locked component corrections and reliability gates."""

import numpy as np
import torch
from torch.nn import functional as F
from types import SimpleNamespace


def moments(z):
    return z.view(*z.shape[:2], -1, 12).mean(-1, True)


def decomp(z):
    mu = moments(z)
    return mu, z.unflatten(-1, (-1, 12)) - mu


def segment(q, u, h, e):
    a = q.a[:, :, u:h].contiguous()
    diff = q.delta[:, :, u:h].contiguous()
    m = a + diff
    l, dl, rl, w, dw, rw, ab, bias, err = e.unbind(-1)

    # Stable when sources agree. Penalise observed regressions relative to signal energy.
    def gate(g, dd, r):
        return (
            1.08 + 0.66 * (g + 0.20 * ab * dd / (dl + dw + 0.0001)) / (dd + 0.016 * r + 0.0001)
        ).clamp(0, 1)

    wl = gate(l, dl, rl)
    ww = gate(w, dw, rw)
    p = q.conf[:, :, :, u // 12 : h // 12]
    # The proxy is a conservative multiplier. Abrupt out-of-scale moves cost more.
    c = (1.045 + 0.65 * p).clamp(0.25, 1)
    a4 = a.unflatten(-1, (-1, 12))
    el, ew = decomp(diff)

    def expand(v):
        return v[:, :, None, None]

    def mix(g1, g2):
        return (a4 + g1 * el + g2 * ew).flatten(2)

    pl = c[:, :, 0, :, None]
    pw = c[:, :, 1, :, None]
    shock = (el.abs() / (q.sc[:, :, :, None] + 0.01) - 0.38).clamp_min(0)
    gl = expand(wl) * pl / (1 + 1.6 * shock)
    gw = expand(ww) * pw
    return {"A": a, "M": m, "Trust": mix(gl, gw)}, bias[:, :, None]


def refs(q, u, h, bias):
    lead = torch.arange(u, h)
    cycle = q.template[:, :, lead % q.day]
    profile = cycle - q.center
    return dict(
        Neural=q.aux[:, :, u:h],
        Daily=cycle,
        Aligned=q.m + profile,
        Recent=q.m,
        Stable=q.slow,
        Local=q.trend,
        Weekly=q.period[:, :, lead % q.period.shape[2]],
        Bias=-bias,
        Drift=q.trend - q.slow,
    )


def component(pred, refs, k, name):
    if name == "Keep":
        return 0.0
    if name in ["Drift", "Bias"]:
        return refs[name][:, :, :, None]
    v = refs[name]
    z = (v - pred).contiguous()
    return decomp(z)[k]


def selected(z, ref, choice, l, r):
    pred = z.unflatten(2, (-1, 12)).clone()
    for k, opts in enumerate(choice):
        if len(opts) == 1:
            name, w = opts[0]
            if w:
                pred.add_(component(z, ref, k, name), alpha=w)
        else:
            # group vectorised calibration by source
            sub = opts[l:r]
            for name in sorted(set(c[0] for c in sub) - {"Keep"}):
                idx = torch.tensor([j for j, c in enumerate(sub) if c[0] == name])
                if len(idx) == 0:
                    continue
                w = torch.tensor([sub[j][1] for j in idx])[:, None, None]
                v = component(z[:, idx], {name: ref[name][:, idx]}, k, name)
                pred[:, idx] += w * v
    return pred.flatten(2)


def weight(stats):
    # Defaults to M. Positive first four entries are rewards and magnitudes for each component.
    r = []
    for x in stats:
        dl, ml, dw, mw, ma = x.unbind(2)
        mixed = ma / (ml + mw + 0.10)
        r.append(
            torch.stack(
                [0.70 * dl / (ml + 0.10) + 0.30 * mixed, 0.70 * dw / (mw + 0.10) + 0.30 * mixed], 2
            )
        )
    return 0.6 * r[0] + 0.4 * r[1]


def gate(v):
    return (1.12 + 5 * v).clamp(0, 1)


def correct(pred, ref, plan):
    if not ref:
        return pred
    z = pred.clone()
    for i, v in ref.items():
        k, w = plan[i]
        if not w:
            continue
        x = pred[:, i].unflatten(-1, (-1, 12))
        z[:, i] = (x + w * (v[k] - x.mean(2, True))).flatten(1)
    return z


def design(t, day):
    angle = t.double() * (2 * np.pi / (365.25 * day))
    return torch.stack([torch.ones_like(angle), angle.sin(), angle.cos()], -1)


def annual(d):
    x = d.x[:, : d.a].double()
    if d.a < 350 * d.day:
        return [], [], None
    u = design(torch.arange(d.a), d.day)
    w = torch.linalg.lstsq(u, x.T).solution
    r2 = 1.0 - (x.T - u @ w).var(0) / x.var(1).clamp_min(0.00001)
    ids = torch.where(r2 >= 0.35)[0]
    if not len(ids):
        return [], [], None
    # Multi-resolution annual memory. The forecast curve after a is an extrapolation from training only.
    cal = design(torch.arange(d.N + d.h), d.day)
    flat = (cal @ w[:, ids]).T
    phase = torch.empty_like(flat)
    for k in range(d.day):
        m = torch.linalg.lstsq(u[k :: d.day], x[ids, k :: d.day].T).solution
        phase[:, k :: d.day] = (cal[k :: d.day] @ m).T
    L = 21 * d.day
    t = d.ids
    z = d.x[ids].double() - flat[:, : d.N]
    cs = F.pad(z.cumsum(1), (1, 0))
    shift = ((cs[:, t] - cs[:, t - L]) / L).T.float().clamp(-1.25, 1.25)
    return ids.tolist(), r2[ids].tolist(), (flat.float(), phase.float(), shift)


def references(d, bank, u, h, idx):
    flat, phase, shift = bank
    ix = d.ids[:, None] + torch.arange(u, h)
    normal = moments(flat[idx, ix][:, None])[:, 0]
    profile = moments(phase[idx, ix][:, None])[:, 0]
    off = shift[:, idx, None, None]
    return [normal, profile, normal + 0.6 * off, profile + 0.6 * off]


def context(d, a, delta, l=0, r=None):
    r = d.c if r is None else r
    t = d.ids
    C = r - l

    assert delta.shape == a.shape
    x = d.x[l:r]
    u = x[:, t[:, None] + torch.arange(-d.L, 0)].transpose(0, 1).contiguous()
    c = torch.arange(l, r).expand(len(t), -1).flatten()
    aux = []
    confidence = []
    for net in d.nets:
        y = []
        g = []
        for v, b in zip(u.flatten(0, 1).split(2048), c.split(2048)):
            p, q, _, _, _ = net(v, b)
            y.append(p)
            g.append(q)
        aux.append(torch.cat(y).reshape_as(a))
        confidence.append(torch.cat(g).view(len(t), C, 2, -1))
    aux = sum(aux) / len(aux)
    conf = sum(confidence) / len(confidence)
    # History features measured strictly before t.
    day = d.day
    week = d.week
    last = u[:, :, -96:]
    v, m = torch.var_mean(last, dim=2, keepdim=True, correction=0)
    sc = (v + 0.02).sqrt()
    slow = u.mean(2, True)
    daily = u[:, :, -7 * day :].reshape(len(t), C, 7, day)
    template = 0.6 * daily.mean(2) + 0.4 * daily.median(2).values
    trend = u[:, :, -day:].mean(2, True)
    center = template.mean(2, True)
    period = (
        u[:, :, -week:] if d.L < 2 * week else 0.5 * (u[:, :, -week:] + u[:, :, -2 * week : -week])
    )
    return SimpleNamespace(
        t=t,
        C=C,
        a=a,
        delta=delta,
        conf=conf,
        aux=aux,
        m=m,
        sc=sc,
        slow=slow,
        day=day,
        trend=trend,
        template=template,
        center=center,
        period=period,
        x=x,
    )
