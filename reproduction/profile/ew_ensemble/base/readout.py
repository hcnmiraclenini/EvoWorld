"""候选曲线合成后再按局部水平和高峰状态修正。"""

import torch.nn.functional as F
import torch
from .features import hist, clock
from .events import forecast_h, retreat
from .profiles import choices, combine_traffic, levels, apply
from .adapters import active, changes, combine
from .level import identify, daily, readoutE


def evaluate(x, m, i, add, net, bank, weights):
    X = hist(x, i)
    n = m.n
    T = n == "Traffic"
    stack = m.pathways(i)
    old = stack[4 if T else 3].clone()
    if add is not None:
        branch, cfg = add
        mask = active(X) if T else torch.ones_like(X[..., 0], dtype=torch.bool)
        row, ch = torch.where(mask)
        if len(row):
            z = changes(
                n,
                X[mask],
                (m.base.d.G @ X)[mask],
                m.phase[i][row],
                (old[mask], stack[0][mask], stack[1][mask]),
                branch,
                ch,
            )
            old[mask] += combine(z, cfg["weights"])
    ds = combine_traffic(X, old, net, bank) if T else levels(X, old, net, stack[0])
    return old, apply(ds, old, weights)


def branches(x, i, r2, r, d, fit, w, bank):
    X = hist(x, i)
    H = r2.size(-1)
    if r.n == "ETTh1":
        core = r.base.outputs(i)[0]
        v = d(r.base.d.inputs(i, H))
        final = readoutE(X, core, v, H, fit, w)
        lev = daily(core - r2)
        return [r2, final, r2 + lev, core], {"level": lev, "wave": final - r2 - lev}
    ds = choices(X, r2, d, bank)
    delta = {k: v * a for (k, v), a in zip(ds.items(), w) if a}
    u = delta["common"] + delta["near"]
    return [r2, r2 + sum(delta.values()), r2 + u, r2 + delta["volatile"]], delta


V = ["ETTh1", "ETTh2", "Traffic"]


def ect(X, base, core, local, pack):
    H = base.size(-1)
    t = torch.arange(H, device=X.device)
    q, g, bias, noise, confidence = identify(X, pack, H)
    m = X.mean(-1, True)
    sd = X.std(-1, keepdim=True)
    # A stable new level must be protected, even when far from its training mean.
    unstable = X.unflatten(-1, (4, 24)).mean(-1).std(-1, keepdim=True)

    mobile = ((sd - 0.22) / 0.59).clamp(0, 1)
    center = 1 / (1 + (m / (sd + 0.22)).square())
    soft = mobile * (0.22 + 0.78 * center)
    keep = (0.8 * g + 0.2 * unstable / (unstable + 0.28)).clamp(0, 1)
    # Soft gate is history-dependent, per sample, channel and day. Day means
    # of the shape-only residuals are identically zero.
    k = daily(soft * (0.30 + 0.70 * keep) * (1 - 0.30 * torch.exp(-t / 50)))
    level = daily(base)
    anchor = daily(core)
    wave = lambda y: y - daily(y)
    err = bias * torch.exp(-t / 72)
    drift = X[..., -24:].mean(-1, True) - m
    sday = (noise - 0.45).clamp(0, 1)
    alt = wave(local)
    d = {
        "switch": k * (daily(local) - anchor),
        "history": daily(g * (m - level)),
        "bias": daily(-err),
        "revert": daily(-m.clamp(-1.6, 1.6) * soft * (1 - torch.exp(-t / 129))),
        "inertia": daily(confidence * drift * torch.exp(-t / 78)),
        "localshape": alt - wave(base),
        "smooth": wave(q) - alt,
        "weak": wave(-sday * alt * (1 - torch.exp(-t / 96))),
        "repeat": wave(X.unflatten(-1, (4, 24)).mean(-2)[:, :, t % 24]) - alt,
    }
    return d, k


def align(X, p, y, bank, ext):
    B, C, H = y.shape
    dv = X.device
    b, c = torch.where(ext[..., 0] > 0.001)
    fields = {k: torch.zeros_like(y) for k in ("saturation", "transfer", "asym", "stable")}
    if not len(b):
        return fields
    x = X[b, c]
    pred = y[b, c]
    w = ext[b, c]
    lag = torch.arange(-96, 0, device=dv)
    t = torch.arange(H, device=dv)
    ix = (p[b, None] + lag) % 168
    dest = (p[b, None] + t) % 168
    low = x.kthvalue(19, -1, True).values
    amp = (x.amax(-1, True) - low).clamp_min(0.8)
    u = ((x - low) / amp).clamp(-0.06, 1.05)

    # Training shape library, with several monotone transfer curves to allow for sensor changes.
    v = bank.flatten(0, 1)
    q = v.kthvalue(38, -1, True).values
    norm = ((v - q) / (v.amax(-1, True) - q).clamp_min(0.45)).clamp(0, 1)
    mix = torch.cat(
        [
            norm,
            (1.46 * norm - 0.32).clamp(0, 1),
            (norm**2),
            ((norm - 0.38) * 3.2).sigmoid() * 1.5 - 0.34,
        ],
        0,
    ).clamp(0, 1)
    far = torch.exp(lag / 130)

    def match(values, lib):
        cue = x.new_zeros(len(x), 168).scatter_(1, ix, values * far)
        support = x.new_zeros(len(x), 168).scatter_(1, ix, far.expand(len(x), -1))
        dist = support @ lib.square().T - 2 * cue @ lib.T
        neg, j = (-dist).topk(48, 1)
        weights = (neg * 4.2).softmax(1)
        return (lib[j] * weights[:, :, None]).sum(1).gather(1, dest)

    donor = match(u, mix)
    score = match((u > 0.42).float(), (mix > 0.42).float())
    h = low + amp * (0.03 + 0.90 * score)
    fields["saturation"][b, c] = w * (h - pred)
    fields["transfer"][b, c] = w * (low + amp * donor - pred)
    fields["asym"][b, c] = w * (low + amp * (donor.sqrt() * 0.94 + 0.012) - pred)
    # Separate the leading edge of each retained pulse from the recovery side.
    past = F.pad(pred[..., :-1], (1, 0), value=0)
    past[:, 0] = x[:, -1]
    fall = (past - pred).relu() / amp
    fields["stable"][b, c] = -w * amp * fall * (1 - score)
    return fields


def road(X, base, pack, bank):
    y, on, off, sc = forecast_h(X, pack, base.size(-1))
    th = pack[1]["th"]
    t = torch.arange(base.size(-1), device=X.device)
    sd = X.std(-1, keepdim=True)
    gap = X.amax(-1, True) - X.amin(-1, True)
    r = ((sd - 0.95) / 1.15).clamp(0, 1) * ((gap - 3.5) / 5).clamp(0, 1)
    ext = ((sd - 2.8) / 3).clamp(0, 1) * ((gap - 12) / 6).clamp(0, 1)
    p = clock(X, pack[1]["tab"], "Traffic")
    d = {
        "ordinary": (1 - r) * (y - base),
        "high": r * (1 - ext) * (y - base),
        "near": (1 - ext) * (y - base) * torch.exp(-t / 19),
        "shock": ext * (y - base),
    }
    d.update(align(X, p, base, bank, ext))
    return d, (on, off, sc, th)


def adjust(y, aux, gate):
    on, off, s, th = aux
    # Decision uses only anticipated state probabilities, never observed future events.
    drop = retreat(y, on, off, s, th)
    p = th[None, :, None]
    penalty = drop * ((off - 0.03) / 0.14).clamp(0.10, 1) * ((0.68 - on) / 0.35).clamp(0, 1)
    restart = (
        (0.15 * s + 0.03)
        * ((on - 0.36) / 0.30).clamp(0, 1)
        * ((0.29 - off) / 0.24).clamp(0, 1)
        * torch.exp(-(y - p).abs() / (0.42 * s + 0.10))
    )
    return y + gate[0] * penalty + gate[1] * restart


def apply4(n, base, ds, aux, cfg):
    d = {k: u * cfg["weights"][k] for k, u in ds.items() if cfg["weights"][k]}
    main = base + sum(d.values())
    if n == "Traffic":
        result = adjust(main, aux, cfg["gate"])
        d["decision"] = result - main
        return result, main, d
    # isolate the entire learned level update, retaining the new shape
    level = daily(main - base)
    return main, main - level, d


def innovations(X, base, pack):
    H = base.size(-1)
    y, g, b, noise, c = identify(X, pack, H)
    h = torch.arange(H, device=X.device)
    a = torch.exp(-h / 9)
    u = torch.exp(-h / 80)
    day = X.unflatten(-1, (4, 24))
    m = X.mean(-1, True)
    sd = X.std(-1, keepdim=True)
    recent = day[..., -1, :].mean(-1, True)
    mu = day.mean(-1)
    var = mu.std(-1, keepdim=True)
    last = X[..., -1:]
    shift = last - base[..., :1]
    d0 = X[..., -3:].mean(-1, True) - X[..., -6:-3].mean(-1, True)
    step = (X[..., -1:] - X[..., -2:-1]).clamp(-2, 2)
    fixed = day.mean(-2)[..., h % 24]
    res = base - daily(base)
    high = (sd / (var + 0.2)).clamp(0, 1)
    pd = day - day.mean(-1, True)
    wave = pd.mean(-2)
    sig = (
        (wave.square().mean(-1, True) + 0.001) / (pd.square().mean((-1, -2))[..., None] + 0.01)
    ).clamp(0, 1)
    hold = mu[..., -1:] - mu[..., -2:-1]
    drift = hold.clamp(-0.7, 0.7) * torch.sigmoid(
        hold * (mu[..., -2:-1] - mu[..., -3:-2]) / (var.square() + 0.06)
    )
    # The clipped, zero-lag innovations address a level shock. Peak and cycle terms have zero day average.
    out = {
        "jump": shift * a,
        "recent": (last - base) * a,
        "damped": step * a,
        "velocity": d0 * a,
        "echo": (day[..., -1, :][..., h % 24] - base) * u,
        "slow": (recent - daily(base)) * u,
        "drift": drift * (1 - u),
        "quiet": (m - daily(base)) * (1 - high),
        "stable": (fixed - base) * sig,
        "flat": -res * (1 - sig) * (1 - u),
        "phase": (y - daily(y) - res) * sig,
        "shrink": (daily(y) - daily(base)) * (1 - g),
        "confidence": (y - base) * a,
        "bias": -b * (1 - g) * u,
        "shift": (recent - m) * (1 - c) * u,
        "signal": (m - daily(base)) * (1 - sig) * (1 - u),
        "retention": (m - daily(base)) * (1 - g) * u,
        "excess": -res * (sd - 0.8).clamp(0, 1),
        "displace": (daily(base) - m) * torch.exp(-h / 48),
        "phasegain": res * (sig - 0.4) * (1 - u),
    }
    return out


def advanced(n, base, ds, aux, X, pack, cfg):
    result, control, attr = apply4(n, base, ds, aux, cfg)
    if n != "Traffic" and cfg.get("innovation"):
        more = innovations(X, result, pack)
        update = {k: more[k] * v for k, v in cfg["innovation"].items() if v}
        result = result + sum(update.values())
        if update:
            attr["innovation"] = sum(update.values())
        control = result - daily(result - base)
    return result, control, attr
