"""按历史活动度加权候选。需要时检索训练段相似周。"""

import torch
from .features import PER


def change(n, x):
    if n == "Traffic":
        return ((x.std(-1, keepdim=True) - 1.45) / 1.45).clamp(0, 1)
    if n == "Electricity":
        return ((x.abs().amax(-1, True) - 3) / 3).clamp(0, 1)
    if n.startswith("PEMS"):
        return ((x.amax(-1, True) - 3) / 2.5).clamp(0, 1)
    return ((x.std(-1, keepdim=True) - 0.25) / 0.6).clamp(0, 1)


def daily(n, x, tab, p, H):
    d = x.device
    t = torch.arange(H, device=d)
    future = (p[:, None] + t) % 168
    past = (p[:, None] + torch.arange(-96, 0, device=d)) % 168
    old = tab[past].transpose(1, 2)
    anchor = tab[future].transpose(1, 2)
    residual = x - old
    # posterior of a phase-matched local change, conditional on the activity class
    v, m = torch.var_mean(residual, -1, correction=0, keepdim=True)
    group = tab.reshape(7, 24, -1).mean((1, 2)).argsort().argsort() >= 2
    ix = t[:, None] % 24 + torch.arange(4, device=d) * 24
    match = group[past // 24][:, ix] == group[future // 24][:, :, None]
    k = 0.09 + 0.91 * match.float()
    w = k / k.sum(-1, True)
    r = (residual[..., ix] * w[:, None]).sum(-1)
    cyc = m + 0.70 * (r - m) + 0.15 * ((r - m).roll(1, -1) + (r - m).roll(-1, -1))
    # at the endpoints use only the position itself to avoid any request-length dependence
    r_prev = (residual[..., (ix - 1) % 96] * w[:, None]).sum(-1)
    r_next = (residual[..., (ix + 1) % 96] * w[:, None]).sum(-1)
    cyc = 0.7 * r + 0.15 * (r_prev + r_next)
    trend = residual[..., -12:].mean(-1, True) - m
    neutral = anchor + m
    mode = anchor + cyc
    var, c0 = torch.var_mean(old, -1, correction=0, keepdim=True)
    scale = ((x - x.mean(-1, True)) * (old - c0)).mean(-1, True)
    beta = ((scale + 0.06) / (var + 0.06)).clamp(-0.2, 2.6)
    affine = neutral + (beta - 1) * (anchor - c0)
    return [neutral, mode, affine, neutral + trend * torch.exp(-t / 72)]


def local_basis(n, x, H):
    b, c, _ = x.shape
    t = torch.arange(H, device=x.device)
    r = x[..., -12:].mean(-1, True)
    m = x.mean(-1, True)
    if PER[n] == 24:
        cyc = x.unflatten(-1, (4, 24)).mean(2)[..., t % 24]
    else:
        cyc = x[..., t % 96]
    return [m.expand(-1, -1, H), m + (r - m) * torch.exp(-t / 48), cyc]


def design(n, x, old, scalar):
    # Separate amplitude and static offset, keeping the newest innovation as a separate state.
    u = x - old
    mean = u.mean(-1, True)
    mu = (1 - scalar) * mean + scalar * (0.8 * u[..., -4:].mean(-1, True) + 0.2 * u[..., -1:])
    s = (u.var(-1, keepdim=True, correction=0) + 0.04).sqrt()
    a = (u - mu) / s
    sm = a.unflatten(-1, (12, 8)).mean(-1)
    d = a[..., -12:].mean(-1, True)
    z = torch.cat([a, sm * 1.5, a[..., -4:] * 1.5, d * 2], -1)
    return z, mu, s


def impulse(n, x, p, tab, h, sol):
    dev = x.device
    t = torch.arange(h, device=dev)
    past = tab[(p[:, None] + torch.arange(-96, 0, device=dev)) % len(tab)].transpose(1, 2)
    future = tab[(p[:, None] + t) % len(tab)].transpose(1, 2)
    period = 168 if n in ["Traffic", "Electricity"] else PER[n]
    idx = torch.where(t < 336, t, 336 - period + (t - 336) % period)
    out = []
    for k in range(2):
        z, u, s = design(n, x, past, 0.68 * k)
        y = z @ sol[k]
        out.append(future + u + s * y[..., idx])
    return out


def peak_prior(x, phase, tab, H):
    # Learn the two activity classes on the training week. Phase and recurrence inferred locally.
    t = torch.arange(H, device=x.device)
    fut = (phase[:, None] + t) % 168
    past = (phase[:, None] + torch.arange(-96, 0, device=x.device)) % 168
    hour = (past % 24)[:, None]
    high = tab.view(7, 24, -1).mean((1, 2)).argsort().argsort() >= 2
    work = high[fut // 24][:, None]
    observed = high[past // 24][:, None]
    morning = ((hour >= 3) & (hour <= 10)).float()
    afternoon = ((hour >= 12) & (hour <= 20)).float()
    p = x.amax(-1, True)

    event = (x > (0.53 * p).clamp_min(4.0)).float()
    rate = event.sum(2, True)
    freq = (event * morning * observed).sum(-1, True)
    aft = (event * afternoon * observed).sum(-1, True)
    direction = ((freq + 0.8) / (freq + aft + 1.6)).clamp(0.02, 0.98)
    g = (
        ((p - 9) / 8).clamp(0, 1)
        * ((rate - 3) / 9).clamp(0, 1)
        * ((x.std(-1, keepdim=True) - 2) / 2).clamp(0, 1)
    )
    hour1 = (fut % 24)[:, None]
    shape = tab.reshape(7, 24, -1).mean(2)
    first = shape[high, :12].mean(0).argmax().float()
    late = shape[high, 12:].mean(0).argmax().float() + 12
    rest = shape[~high].mean(0).argmax().float()

    def estimate(group, hourmask, prior):
        prob = group * hourmask * event
        return ((prob * hour).sum(2, True) + prior * 6) / (prob.sum(2, True) + 6)

    center1 = estimate(observed, morning, first - 1)
    center2 = estimate(observed, afternoon, late)
    center3 = estimate(~observed, ((hour >= 7) & (hour <= 17)).float(), rest)

    def pulse(center, width):
        # Smoothed entry and exit, sharply capped at one.
        dt = (hour1 - center).abs()
        return torch.sigmoid((width - dt) * 1.8)

    nosat = tab[fut].transpose(1, 2)
    maxa = (p - tab.mean(0)[None, :, None]).clamp_min(0)
    prior = []
    for width in [1.5, 2.25, 3.0]:
        am = pulse(center1, width)
        pm = pulse(center2, width)
        restwave = pulse(center3, width + 1.2)
        reg = direction * am + (1 - direction) * pm
        s = torch.where(work, reg, restwave)
        prior.append(nosat + maxa * s)
    return g, prior


def read1(n, x, arr, weights):
    gate = change(n, x)
    w = weights[0]
    v = weights[1]
    a = 0
    for j, y in enumerate(arr):
        if w[j] != 0 or v[j] != 0:
            a = a + (w[j] + gate * (v[j] - w[j])) * y
    return a


def pulse_evidence(x, p, tab, H):
    # Group days by train traffic, and estimate whether peaks enter from morning or evening.
    dt = x.device
    t = torch.arange(H, device=dt)
    at = (p[:, None] + t) % 168
    old = (p[:, None] + torch.arange(-96, 0, device=dt)) % 168
    day = tab.reshape(7, 24, -1).mean((1, 2))
    week = day.argsort().argsort() >= 2
    wd = week[old // 24][:, None]
    h0 = (old % 24)[:, None]
    hour = (at % 24)[:, None]
    span = x.amax(-1, True) - x.amin(-1, True)
    q = (x.amax(-1, True) * 0.49).clamp_min(4.5)
    occ = (x > q).float()
    a = (occ * wd * (h0 >= 3) * (h0 <= 9)).sum(-1, True)
    b = (occ * wd * (h0 >= 13) * (h0 <= 19)).sum(-1, True)
    morning = (a + 0.3) / (a + b + 0.6)
    visible = occ.unflatten(-1, (4, 24)).amax(-1).sum(-1, True)
    gate = (
        ((span - 10.0) / 10).clamp(0, 1)
        * ((visible - 1) / 1.6).clamp(0, 1)
        * ((occ.sum(-1, True) - 4) / 6).clamp(0, 1)
    )

    # Infer phase offsets from history with a prior centered on the first daily rise.
    def center(mask, anchor):
        return ((h0 * mask * occ).sum(-1, True) + anchor * 8) / ((mask * occ).sum(-1, True) + 8)

    profile = tab.view(7, 24, -1).mean(2)
    work = profile[week].mean(0)
    quiet = profile[~week].mean(0)
    am = center(wd * (h0 >= 3) * (h0 <= 9), work[:11].argmax().float() - 1.25)
    pm = center(wd * (h0 >= 13) * (h0 <= 19), work[12:].argmax().float() + 12)
    rest = center((~wd) * (h0 >= 7) * (h0 <= 17), quiet.argmax().float())
    weekday = week[at // 24][:, None]
    before = (week & ~week.roll(-1))[at // 24][:, None]
    slope = (day[at // 24][:, None] - day.min()) / (day.max() - day.min() + 0.01)
    intensity = (x - q).relu().sum(-1, True) / (occ.sum(-1, True) + 0.2) + q
    top = 0.76 * x.amax(-1, True) + 0.24 * intensity
    ref = tab[at].transpose(1, 2)

    def shape(k, c, l):
        # Duration expressed by entry and exit times. A rapid onset and longer tail need not have equal widths.
        return torch.sigmoid((hour - k + c) * 2.9) * torch.sigmoid((k + l - hour) * 1.55)

    f = shape(am, 1.7, 2.15) * morning + shape(pm, 1.9, 1.8) * (1 - morning)
    low = shape(rest, 3.6, 3.6)
    base = torch.where(weekday, f, low * (0.72 + 0.25 * (slope > 0.1)))
    soft = torch.where(before, 0.54 * f + 0.34 * low, base)
    decay = ((x.amax(-1, True) - 10) / 15).clamp(0, 1)
    return [gate, gate * decay], [ref + top * base, ref + top * soft]


def adjust3(n, x, p, tab, v, a, base, net):
    # Readout uses a running low-frequency discrepancy. No future sequence average.
    age = torch.arange(1, v.shape[-1] + 1, device=x.device).float()
    err = base - v
    slow = err.unflatten(-1, (-1, 12)).mean(-1).repeat_interleave(12, -1)
    center = x.mean(-1, True)
    alt = x[..., -12:].mean(-1, True)

    cands = [v, net, base, v + slow, v + (err - slow)]
    if n == "Traffic":
        gates, profiles = pulse_evidence(x, p, tab, v.shape[-1])
        cands += [a + g * (profile - a) for g, profile in zip(gates, profiles)] + [a]
    elif n == "Electricity":
        # counterfactual retracement: how much of the observed level is explained by the calendar?
        t = torch.arange(v.shape[-1], device=x.device)
        r = x - tab[(p[:, None] + torch.arange(-96, 0, device=x.device)) % 168].transpose(1, 2)
        g = (r.std(-1, keepdim=True) / 0.65).clamp(0, 1)
        late = r[..., -24:].mean(-1, True) - r.mean(-1, True)
        mid = tab[(p[:, None] + t) % 168].transpose(1, 2) + r.mean(-1, True)
        cands += [
            v + 0.4 * late * torch.exp(-age / 64),
            v - 0.4 * late * torch.exp(-age / 64),
            v + 0.4 * g * (mid - v),
        ]
    else:
        cands += [
            v + 0.3 * (alt - center) * torch.exp(-age / 104),
            v - 0.3 * (alt - center) * torch.exp(-age / 104),
        ]
    return cands


def lookup(n, x, p, bank, tab, H):
    # Address by latent weekly phase. No absolute time index is used.
    B, C, L = x.shape
    dt = x.device
    t = torch.arange(H, device=dt)
    phase = p[:, None] + torch.arange(-96, 0, device=dt)
    # Align history with a train calendar. Query 12- or 24-dimensional coarse descriptors.
    idx = phase[:, 1::4]
    tr = bank.float().permute(1, 0, 2).contiguous().flatten(1)
    W = len(bank) - 3
    cols = idx[:, None, :] + 168 * torch.arange(1, W + 1, device=dt)[None, :, None]
    past = tr[:, cols].permute(1, 0, 2, 3)
    src = x.unflatten(-1, (24, 4)).mean(-1)
    z = src.unsqueeze(2)
    diff = (past - z).clamp(-4, 4)
    level = diff.mean(-1, True)
    cost = (diff - level).square().mean(-1) + 0.38 * level.squeeze(-1).square()
    # Regime uncertainty estimated from typical errors within each bank.
    v = cost.mean(-1, True)
    sim = -(cost / (v + 0.02)).clamp_max(4.0)
    sys = sim.mean(1, True)
    score = 5 * sim + 12 * sys
    weight = torch.softmax(score, 2)
    elite, which = weight.topk(10, dim=-1)
    elite = elite / elite.sum(-1, True)
    bias = level.squeeze(-1).gather(2, which)
    # Dissipative daily residual followed by an exactly weekly orbit after 336.
    pred = []
    for j in range(10):
        out = which[..., j] + 1
        target = p[:, None, None] + out[..., None] * 168 + torch.where(t < 336, t, 168 + t % 168)
        val = tr[torch.arange(C, device=dt)[None, :, None], target]
        pred.append((val, bias[..., j : j + 1], elite[..., j : j + 1]))
    temp = sum(z * w for z, _, w in pred)
    offset = sum(o * w for _, o, w in pred)
    return temp, offset


def inferred(n, x, p, tab, H, y, bank):
    t = torch.arange(H, device=x.device)
    template, offset = lookup(n, x, p, bank, tab, H)
    calm = 1 - change(n, x)
    rate = torch.exp(-t / 160)
    same = template - offset
    moved = template - (0.42 + 0.58 * rate) * offset
    return [y, y + calm * (same - y), y + calm * (moved - y)]


def align(n, x, p, tab, H, y):
    # Cycle-consistent state, condition on history range instead of a sensor id.
    t = torch.arange(H, device=x.device)
    histtab = tab[(p[:, None] + torch.arange(-96, 0, device=x.device)) % 168].transpose(1, 2)
    futtab = tab[(p[:, None] + t) % 168].transpose(1, 2)
    resid = x - histtab
    q = resid.mean(-1, True)
    m = futtab + q
    err = y - m
    observed = resid.unflatten(-1, (4, 24))
    avg = observed.mean(-2)
    daily = (avg - q)[..., t % 24]
    stability = observed.std(-2, correction=0).mean(-1, True) + 0.03
    # Leave-one-day-out reliability conditioned on dispersion of the latest four observed cycles.
    swing = avg.std(-1, keepdim=True, correction=0)
    confidence = swing.square() / (swing.square() + stability.square() * 0.45)
    smooth = (y - m).unflatten(-1, (-1, 12)).mean(-1).repeat_interleave(12, -1)
    if n == "Electricity":
        a = confidence * daily
        return [
            y + 0.5 * (a - err),
            y + 0.4 * (a - (err - smooth)),
            y + 0.36 * smooth,
            y - 0.36 * smooth,
        ]
    gates, profiles = pulse_evidence(x, p, tab, H)
    g = gates[1]
    b = profiles[1]
    # Study asymmetric confidence when no prior activation is observed in a given day class.
    hold = (x.amax(-1, True) - x.amin(-1, True)).clamp_min(0.3)
    s = (x >= (x.amin(-1, True) + 0.48 * hold)).float()
    occ = s.mean(-1, True)
    event = (b - futtab).clamp_min(0)
    area = occ * hold
    cap = (area / (0.21 * hold + 0.1)).clamp(0.68, 1.35)
    return [
        y + g * (b - y),
        y + g * (futtab + event * cap - y),
        y + g * (futtab + 0.78 * event - y),
        y + 0.35 * (1 - g) * (confidence * daily - err),
    ]
