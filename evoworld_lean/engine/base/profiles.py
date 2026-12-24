"""根据相似历史和通道活动度生成多种波形与高峰修正。"""

import torch.nn.functional as F
import torch
from .features import clock
from .events import forecast


def parts(X, old, net, p=None):
    model, w = net
    B, C, H = old.shape
    dv = X.device
    tab = w["tab"]
    week = w["week"]
    if p is None:
        p = clock(X, tab, "Traffic")
    x = X.flatten(0, 1)
    N = len(x)
    c = torch.arange(C, device=dv).repeat(B)
    p = p.repeat_interleave(C)
    nb = (w["G"] @ X).flatten(0, 1)
    t = torch.arange(H, device=dv)
    lag = torch.arange(-96, 0, device=dv)
    fh = (p[:, None] + t) % 168
    lh = (p[:, None] + lag) % 168
    old = old.flatten(0, 1)
    pred, q, on, off, lo, amp, raw = model(x, nb, p, tab, week, c, H)
    sd = x.std(-1, keepdim=True)
    ext = ((sd - 1.6) / 2.6).clamp(0, 1) * ((amp - 7) / 6).clamp(0, 1)
    # Station-level hazard determined by recurrence, clock and the decline after a peak.
    # Type-specific local profile. Give more mass to recently observed complete peaks.
    z = ((x - lo) / amp).clamp(-0.1, 1.0)
    high = (z > 0.40).float()
    days = high.reshape(N, 4, 24).amax(2).sum(1, True)
    reliability = ((days - 0.75) / 1.7).clamp(0, 1)
    prior = tab[fh, c[:, None]]
    histprior = tab[lh, c[:, None]]
    near = week[lh // 24].long()
    target = week[fh // 24].long()
    addr = (lh % 24) + 24 * near
    request = (fh % 24) + 24 * target
    empty = x.new_zeros(N, 48)

    def pool(val):
        return empty.scatter_add(1, addr, val)

    def read(u):
        return u.gather(1, request)

    hits = pool(high)
    samples = pool(torch.ones_like(high))
    weight = pool(z.relu().square())
    # Once a peak exits, borrow local evidence for a second onset only from comparable days.
    delta = z[:, 1:] - z[:, :-1]
    fall = F.pad((-delta).relu(), (1, 0))
    ended = pool(fall)
    base = 0.65 * lo + 0.35 * (x.amin(-1, True) + 0.12)

    wh = lh % 24

    def mass(l, r):
        return (high * (wh >= l) * (wh < r) * near).sum(1, True)

    morning = mass(3, 10)
    late = mass(12, 20)
    frac = (morning + 0.6) / (morning + late + 1.2)
    hr = torch.arange(48, device=dv)[None] % 24

    def pulse(l, r):
        return ((hr - l + 0.4) * 3.6).sigmoid() * ((r - hr - 0.65) * 2.8).sigmoid()

    offday = 0.76 * pulse(9, 16)
    work = 0.9 * pulse(4, 8.5) * frac + 0.85 * pulse(13, 18) * (1 - frac)
    proto = torch.cat([offday.expand(N, -1)[:, :24], work[:, :24]], 1)
    local = (weight + 2 * proto.square()) / (samples + 2)
    survival = (hits + 2.5 * proto) / (samples + 2.5)
    surv = (survival - 0.20 * ended / (samples + 0.7)).clamp(0, 1)
    height = ((pool(high * z) + 2 * 0.87) / (hits + 2)).clamp(0.4, 1)
    # Avoid persistent afternoon echoes if only the morning event has repeated.
    recurring = base + amp * (0.042 + 0.92 * read(surv * height))
    peak = base + amp * (0.045 + read(proto))
    delayed = (x[:, -1:] - x[:, -4:-1].mean(-1, True)) / amp
    reversion = ((1.1 * delayed).tanh() * torch.exp(-t / 3))[..., :H]
    # All-day high occupancy needs a different state than isolated regular rush events.
    risky = ext * reliability
    local_high = lo + amp * (0.035 + 0.84 * read(local.sqrt()) + 0.09 * reversion)

    support = (0.18 + read(surv) * 1.7 + q * 0.5).clamp(0, 1)
    suppress = (old - lo - 0.088 * amp).relu() * (1 - support)
    # Retain the underlying level when evidence for a fresh event is weak.
    resp = (x - histprior).reshape(N, 4, 24)
    mu = resp.mean((1, 2))[:, None]
    d = resp.mean(1)
    bias = prior + mu * (0.57 + 0.42 * torch.exp(-t / 190)) + 0.38 * (d - mu)[:, t % 24]
    local_anchor = x.reshape(N, 4, 24).mean(1)[:, t % 24]
    fast = (x[:, -2:] - histprior[:, -2:]).mean(1, True)
    bias = bias + 0.52 * (fast - mu) * torch.exp(-t / 4)
    # Collapse to residual coordinates, zero always reproduces the previous model.
    out = {
        "neural": (1 - ext) * (pred - old),
        "template": (1 - ext) * (bias - old),
        "recent": (1 - ext) * (local_anchor - old),
        "height": ext * (raw - old),
        "duration": risky * (recurring - old),
        "restart": risky * (peak - old),
        "energy": risky * (local_high - old),
        "exit": -ext * suppress,
        "tail": (1 - ext) * (pred - old) * torch.exp(-t / 54),
        "bias": (1 - ext) * (old - prior - mu).clamp(-1, 1) * (-1),
    }
    return {k: v.view(B, C, H) for k, v in out.items()}


def ett_features(x):
    m = x.mean(-1, True)
    s = (x.var(-1, keepdim=True) + 0.045).sqrt()
    y = (x - m) / s
    d = y.unflatten(-1, (4, 24))
    u = d.mean(-1)
    h = d.mean(-2)
    # Standardized slow state, within-day shape, trend and inter-channel drift.
    trend = u[..., 3:] - u[..., :1]
    glob = y.mean(1, True).expand_as(y)
    f = torch.cat((y, 0.30 * glob, h, 2 * u, trend, 0.22 * y.abs()), -1)
    return f, m, s


def ett_parts(x, old, betas):
    B, C, H = old.shape
    t = torch.arange(H, device=x.device)
    f, m, s = ett_features(x)
    day = x.reshape(B, C, 4, 24)
    level = day.mean(-1)
    wave = day.mean(2) - m
    same = old.unflatten(-1, (-1, 24)).mean(-1, True).expand(-1, -1, -1, 24).flatten(-2)
    raw = old - same
    lag = t % 24
    ix = torch.where(t < 336, t, 168 + t % 168)
    anchor = m + 0.58 * (level[..., -1:] - m) * torch.exp(-t / 62)
    recent = x[..., -12:].mean(-1, True)
    out = {}
    for k, v in betas.items():
        y = (f.transpose(0, 1) @ v).transpose(0, 1)
        z = m + s * y[..., ix]
        a = z.unflatten(-1, (-1, 24)).mean(-1, True).expand(-1, -1, -1, 24).flatten(-2)
        out[k + "_offset"] = a - same
        out[k + "_wave"] = z - a - raw
    out.update(
        mean=m - same,
        recent=anchor - same,
        cycle=wave[..., lag] - raw,
        damping=-raw * (1 - torch.exp(-t / 128)),
        relax=-same.clamp(-1.5, 1.5) * (1 - torch.exp(-t / 170)),
        persistence=(m - same) * (1 - torch.exp(-t / 170)),
        trend=(recent - m) * torch.exp(-t / 72),
    )
    return out


def apply(ds, old, weights):
    return old + sum(ds[k] * v for k, v in weights.items() if v != 0)


def analog(x, p, y, bank):
    B, C, H = y.shape
    dv = x.device
    sd = x.std(-1)
    peak = x.amax(-1) - x.amin(-1)
    risk = ((sd - 1.18) / 1.40).clamp(0, 1) * ((peak - 4.5) / 4.5).clamp(0, 1)
    bi, ci = torch.where(risk > 0)
    out = {k: torch.zeros_like(y) for k in ["borrow", "strong", "dampen", "taper", "evidence"]}
    if not len(bi):
        return out
    t = torch.arange(H, device=dv)
    lag = torch.arange(-96, 0, device=dv)
    q = x[bi, ci]
    pr = p[bi]
    e = risk[bi, ci, None]
    base = y[bi, ci]
    lo = q.kthvalue(26, -1, True).values
    amp = (q.amax(-1, True) - lo).clamp_min(1.0)
    d = ((q - lo) / amp).clamp(-0.14, 1.0)
    events = torch.sigmoid(18 * (d - 0.40))
    repeated = (events.view(-1, 4, 24).amax(-1).sum(1, True) / 2.4).clamp(0, 1)
    for b0, b1 in [(0, "borrow"), (1, "strong")]:
        # Lookup by 96 history-only phase slots, matching relative shape.
        v = bank[b0]
        k = v.kthvalue(46, -1, True).values
        size = (v.amax(-1, True) - k).clamp_min(0.4)
        shape = ((v - k) / size).clamp(-0.16, 1)
        addr = (pr[:, None] + lag) % 168
        mask = q.new_zeros(len(q), 168).scatter_(1, addr, 1.0)
        cue = q.new_zeros(len(q), 168).scatter_(1, addr, d)
        dist = mask @ shape.square().T - 2 * cue @ shape.T
        vals, ix = (-dist).topk(28, 1)
        w = torch.softmax(vals * 2.0, 1)
        full = (shape[ix] * w[:, :, None]).sum(1)
        future = full.gather(1, (pr[:, None] + t) % 168)
        out[b1][bi, ci] = e * repeated * (lo + amp * future - base)
    # Independent conditions for staying up and starting again. A recent decline
    # should only affect nearby hours, not lower an entire day's amplitude.
    e0 = events.reshape(-1, 4, 24)
    occ = e0.mean(1)[:, t % 24]
    slope = (d[:, -1:] - d[:, -3:-1].mean(1, True)).clamp(-1, 1)
    after = (d[:, -8:].amax(1, True) - d[:, -1:]).relu()
    no_rise = ((0.42 - occ) / 0.42).clamp(0, 1)
    excess = (base - lo - 0.055 * amp).relu()
    out["dampen"][bi, ci] = -e * no_rise * excess
    out["taper"][bi, ci] = -e * excess * torch.exp(-t / 5.0) * (after - slope).clamp(0, 1)
    # Newly observed shapes which are inconsistent with a single rush period.
    support = (d.reshape(-1, 4, 24).square().mean(1)).sqrt()
    out["evidence"][bi, ci] = (
        e * repeated * (lo + amp * (0.76 * support[:, t % 24] + 0.03) - base)
    )
    return out


def combine_traffic(x, old, net, bank):
    p = clock(x, net[1]["tab"], "Traffic")
    return dict(**parts(x, old, net, p), **analog(x, p, old, bank))


def levels(x, old, betas, core):
    ds = ett_parts(x, old, betas)
    y = old.unflatten(-1, (-1, 24))
    z = core.unflatten(-1, (-1, 24))
    diff = (z - y).mean(-1, True).expand_as(y).flatten(-2)
    ds["corelevel"] = diff
    ds["coreshape"] = core - old - diff
    # Estimate if projected level is supported by observations across four days.
    day = x.reshape(len(x), x.size(1), 4, 24)
    daily = day.mean(-1)
    mu = x.mean(-1, True)
    var = daily.std(-1, keepdim=True)
    prior = y.mean(-1, True).expand_as(y).flatten(-2)
    scatter = x.std(-1, keepdim=True)
    deviation = prior - mu
    gate = (deviation.abs() / (0.18 + var + scatter)).clamp(0, 1)
    ds["trim"] = -deviation * gate
    ds["hold"] = (mu - prior) * (1 - gate)
    ds["spread"] = -(old - prior) * ((prior.abs() - 0.25) / 1.3).clamp(0, 1)
    return ds


def choices(X, r2, pack, bank):
    B, C, H = r2.shape
    dev = X.device
    sd = X.std(-1, keepdim=True)
    spread = X.amax(-1, True) - X.amin(-1, True)
    risk = ((sd - 1.0) / 1.35).clamp(0, 1) * ((spread - 4) / 5).clamp(0, 1)
    jump = ((sd - 3.0) / 3.0).clamp(0, 1) * ((spread - 12.0) / 6.0).clamp(0, 1)
    y = forecast(X, pack, H)
    t = torch.arange(H, device=dev)
    D = {
        "common": (1 - risk) * (y - r2),
        "volatile": (1 - jump) * risk * (y - r2),
        "near": (1 - risk) * (y - r2) * torch.exp(-t / 24),
    }
    phase = clock(X, pack[2], "Traffic")
    b, c = torch.where(risk.squeeze(-1) > 0)
    if not len(b):
        D.update(
            {
                k: torch.zeros_like(r2)
                for k in ("match", "down", "up", "event", "analog", "early", "cut")
            }
        )
        return D
    x = X[b, c]
    q = r2[b, c]
    r = risk[b, c]
    low = x.kthvalue(24, -1, True).values
    amp = (x.amax(-1, True) - low).clamp_min(1)
    p = phase[b]
    z = (x - low) / amp
    a = (p[:, None] + torch.arange(-96, 0, device=dev)) % 168
    fh = (p[:, None] + t) % 168
    mask = q.new_zeros(len(p), 168).scatter_(1, a, 1.0)
    # Fit the vertical offset and gain for each training curve before ranking matches.
    # Positive score is the fraction of explained local variance, regularized for flat curves.
    templates = bank.flatten(0, 1)
    v = (templates - templates.mean(-1, True)) / templates.std(-1, keepdim=True).clamp_min(0.25)
    u = z - z.mean(-1, True)
    cue = q.new_zeros(len(p), 168).scatter_(1, a, u)
    cov = cue @ v.T
    center = mask @ v.T / 96
    var = (mask @ v.square().T - 96 * center.square()).clamp_min(0) + 4
    rank = cov.relu().square() / var / (u.square().sum(1, True) + 0.10)
    val, ix = rank.topk(24, 1)
    height = (cov.gather(1, ix) / var.gather(1, ix)).clamp(0, 0.55)
    profile = z.mean(-1, True) + (
        (v[ix] - center.gather(1, ix)[:, :, None]) * (height * (val * 34).softmax(1))[:, :, None]
    ).sum(1)
    prior = profile.gather(1, fh).clamp(-0.05, 1.06)
    gate = ((val[:, 0:1] - 0.18) / 0.48).clamp(0, 1)
    # Separate local decline and recurrence from baseline height and low occupancy.
    normal = (q - low) / amp
    decay = (z[:, -6:].amax(1, True) - z[:, -1:]).clamp(0, 1) * torch.exp(-t / 5)
    pulse = (z.reshape(-1, 4, 24) > 0.38).float().mean(1)[:, t % 24]
    weak = ((0.25 - prior) * 4).clamp(0, 1) * (0.55 - pulse).relu()
    retreat = -(normal - 0.06).relu() * (decay + gate * weak).clamp(0, 1)
    strong = (prior - 0.32).relu() * gate * (pulse + 0.15).clamp_max(1)
    for k, f in [("match", gate * (prior - normal)), ("down", retreat), ("up", strong)]:
        D[k] = torch.zeros_like(r2)
        D[k][b, c] = f * r * amp
    # Align events by type of day. Use a soft template for rare day types.
    extreme = jump[b, c]
    typ = pack[2].reshape(7, 24, -1).mean((1, 2)).argsort().argsort() >= 2
    pos = 24 * typ[a // 24].long() + a % 24
    query = 24 * typ[fh // 24].long() + fh % 24

    def lift(src):
        return q.new_zeros(len(p), 48).scatter_add_(1, pos, src).gather(1, query)

    cnt = lift(torch.ones_like(z))
    freq = lift((z > 0.38).float())
    # Saturated peaks should not force a permanent rise in the quiet level.
    posz = z.clamp(0, 1)
    strength = lift(posz**2)
    rms = ((strength + 1.4 * prior.clamp(0, 1).square()) / (cnt + 1.4)).sqrt()
    peak = lift(posz * (z > 0.38)) / (freq + 0.0001)
    local = (lift(posz) + 1.25 * prior) / (cnt + 1.25)
    duration = (freq + 1.6 * (prior - 0.1).clamp(0, 0.8) / 0.8) / (cnt + 1.6)
    restored = 0.55 * rms + 0.45 * local
    recurrent = 0.04 + duration * (peak * freq + 0.91 * 2) / (freq + 2)
    sharp = (restored - 0.32).relu() * (duration + 0.1).clamp_max(1)
    # Match estimate and new event estimate are separable at large amplitude shifts.
    for k, f in [
        ("event", restored - normal),
        ("analog", gate * (prior - normal)),
        ("early", recurrent - normal),
        ("cut", sharp),
    ]:
        D[k] = torch.zeros_like(r2)
        D[k][b, c] = f * extreme * amp
    D["match"] *= 1 - jump
    D["up"] *= 1 - jump
    return D
