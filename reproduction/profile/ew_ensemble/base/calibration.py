"""R5 的训练期共同预测校正和高峰概率与高度分解。"""

import torch.nn.functional as F
import torch
from .events import crest


def day(x, d):
    return x.unflatten(-1, (-1, d)).mean(-1, True).expand(-1, -1, -1, d).flatten(-2)


def phase(x):
    m = x.mean(-1, True)
    sd = (x.var(-1, keepdim=True) + 0.017).sqrt()
    z = (x - m) / sd
    return m, sd, z


def embed(x):
    m, sd, z = phase(x)
    d = z.unflatten(-1, (4, 24))
    u = d.mean(-1)
    joint = z.mean(1, True).expand_as(z)
    centered = (x - m) / (sd + 0.19)
    a = torch.cat(
        [
            z,
            0.3 * z.abs(),
            0.36 * joint,
            0.32 * centered,
            1.9 * u,
            1.5 * d.mean(-2),
            0.6 * z[..., -8:],
            m.clamp(-2, 2),
            sd.log(),
            torch.ones_like(sd),
        ],
        -1,
    )
    return a, m, sd


def design(x, base):
    a, m, sd = embed(x)
    pp = ((base[..., :96] - m) / sd).clamp(-4.0, 4.0)
    trend = pp.unflatten(-1, (8, 12)).mean(-1)
    z = torch.cat(
        [a, 0.7 * pp, 2.0 * trend, (sd.log() * trend).clamp(-2, 2), torch.tanh(m) * trend], -1
    )
    return z, sd


def mat(A, w):
    return (A.transpose(0, 1) @ w).transpose(0, 1)


def slowfields(n, X, y, params):
    t = torch.arange(y.size(-1), device=X.device)
    idx = torch.where(t < 336, t, 168 + t % 168)
    a, m, sc = embed(X)
    z, sd = design(X, y)
    dur = 24 if n != "ETTm2" else 48
    teach = (sd * mat(z, params["w"])[..., idx]).clamp(-0.36, 0.36)
    reg, pooled = params["ridge"]
    target = m + sc * (0.63 * mat(a, reg) + 0.37 * mat(a, pooled))[..., idx]
    v = day(y, dur)
    wave = y - v
    daily = X.unflatten(-1, (4, 24)).mean(-1)
    first = daily[..., :1]
    last = daily[..., -1:]
    trend = last - first
    cur = last - m
    disp = daily.std(-1, keepdim=True)
    # Check the persistence of the level and the direction of its last two moves.
    up = daily[..., 1:] - daily[..., :-1]
    stable = ((up[..., -1:] * up[..., -2:-1]) / (0.02 + disp.square()) * 2.5).sigmoid()
    persistent = (disp / (0.07 + sd)).clamp(0, 1)
    confidence = 1 / (1 + ((m - last) / (0.17 + sc)).square())
    # A volatile channel with an isolated overshoot reverts faster.
    shock = (((last - daily[..., -2:-1]).abs() - 0.22) / (0.15 + sd)).clamp(0, 1)
    excess = m - v
    velocity = last - v
    tail = day((1.0 - torch.exp(-(t + 1) / 103.0))[None, None, :], dur)
    fast = 1 - tail
    r = day(target, dur) - v
    shape = target - day(target, dur) - wave
    # Long horizon: control movement relative to the most recent stable level.
    q = ((sd - 0.19) / 0.63).clamp(0, 1)
    relative = 1 / (1 + (m / (sc + 0.2)).square())
    quiet = (1 - q) * confidence
    origin = X[..., -1:] - y[..., :1]
    velocity0 = X[..., -1:] - X[..., -2:-1]
    short = torch.exp(-t / (6 if n != "ETTm2" else 12))
    lag = X[..., -6:].mean(-1, True) - last
    harmonic = X.unflatten(-1, (4, 24)).mean(-2)[..., t % 24] if n != "ETTm2" else X[..., t % 96]
    harmonic = harmonic - day(harmonic, dur)
    coherent = (harmonic[..., :96].square().mean(-1, True) / sd.square()).clamp(0, 1)
    return dict(
        unify=teach,
        pull=excess * tail,
        carry=velocity * fast,
        cautious=excess * quiet * tail,
        return0=-m.clamp(-1.6, 1.6) * q * relative * tail,
        retreat=-cur * shock * (1 - stable) * fast,
        slope=trend * stable * persistent * fast,
        follow=cur * stable * tail,
        estimate=r,
        calm=r * (1 - shock) * tail,
        correct=excess * (1 - confidence) * fast,
        brake=-cur * (1 - stable) * tail,
        swing=shape,
        dampen=-wave * (1 - coherent) * tail,
        repeat=(harmonic - wave) * coherent,
        speed=velocity0.clamp(-2, 2) * short,
        initial=origin * short,
        mini=lag * short,
    )


def predictE(n, X, y, params, cfg):
    z = slowfields(n, X, y, params)
    return y + sum(z[k] * v for k, v in cfg.items() if v)


def roadfields(X, Y, pack):

    H = Y.size(-1)
    t = torch.arange(H, device=X.device)
    q, s, k, logit, f, exc, du = crest(X, pack, H)
    p = logit.sigmoid()
    th = pack[1]["th"][None, :, None]
    mean = X.mean(-1, True)
    dep = ((s - 0.95) / 1.6).clamp(0, 1)
    # Keep the prior robust handling of very large scale shifts.
    ext = ((s - 2.4) / 2.0).clamp(0, 1)
    dd = (q - Y) * (1 - 0.92 * ext)
    e = torch.exp(-t / 118)
    elevated = ((Y - mean) / s - 0.48).clamp(0, 1)
    # Reduce the disagreement fraction when the predicted event has just ended.
    gap = (Y - th) / (s + 0.07)
    last = F.pad(Y[..., :-1], (1, 0))
    last[..., 0] = X[..., -1]
    risk = ((-gap) * 5 + 0.8).clamp(0, 1) * ((last - Y) / s + 0.22).clamp(0, 1)
    guard = torch.exp(-gap.abs() / 0.28)
    ratio = (guard * (0.65 + 0.35 * risk)).clamp(0, 1)
    height = s * (p * exc).clamp_max(2.8) * (1 - ext)
    return (
        [
            dd,
            dd * e,
            dd * dep,
            height * e,
            height * (1 - e),
            (q - Y) * elevated * (1 - ext),
            -guard * (0.20 + risk) * s * (1 - ext),
            s * (f + p * exc - du) * (1 - ext),
        ],
        ratio,
        th,
    )


def updateT(y, d, a, c):
    v = sum(w * t for w, t in zip(c, d) if w != 0)
    if not torch.is_tensor(v):
        return y
    return y + v - a * (0.84 * v.relu() + 0.43 * v.clamp_max(0))
