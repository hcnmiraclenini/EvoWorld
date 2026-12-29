"""分离日均水平与波形，并在 96 步历史内部回看两次预测偏差。"""

import torch


def fbank(x):
    m = x.mean(-1, True)
    sc = (x.var(-1, keepdim=True) + 0.008).sqrt()
    z = (x - m) / sc
    d = z.unflatten(-1, (4, 24))
    local = d.mean(-1)
    week = d.mean(-2)
    joint = (z.mean(1, True)).expand_as(z)
    shape = torch.cat(
        [
            z,
            0.18 * z.abs(),
            week,
            0.40 * joint,
            1.6 * local,
            d[:, :, -1, :6].mean(-1, True),
            z[..., -6:].mean(-1, True),
        ],
        -1,
    )
    return shape, m, sc


def daily(y):
    return y.unflatten(-1, (-1, 24)).mean(-1, True).expand(-1, -1, -1, 24).flatten(-2)


def anchors(x, H, fits):
    f, m, sc = fbank(x)
    t = torch.arange(H, device=x.device)
    idx = torch.where(t < 336, t, 168 + t % 168)
    r = {}
    for k, v in fits.items():
        y = (f.transpose(0, 1) @ v).transpose(0, 1)[..., idx]
        r[k] = m + sc * y
    lag = x[..., -24:].mean(-1, True) - m
    r["local"] = (
        m
        + 0.54 * lag * torch.exp(-t / 72)
        + (x.unflatten(-1, (4, 24)).mean(-2) - m)[:, :, t % 24]
    )
    return r


def stackE(x, core, raw, H, fits):
    # Keep the D backbone as an anchor. Calibrate the level shift and waveform independently.
    r = anchors(x, H, fits)
    r = {"D": core, "raw": raw, **r}
    v = torch.stack(list(r.values()), 0)
    d = daily(v.flatten(0, 1)).unflatten(0, (len(r), -1))
    return d, v - d


def readoutE(x, core, raw, H, fits, coeff):
    d, g = stackE(x, core, raw, H, fits)
    return sum(a * b for a, b in zip(d, coeff[0])) + sum(a * b for a, b in zip(g, coeff[1]))


def features(x):
    mu = x.mean(-1, True)
    u = x - mu
    scale = (u.square().mean(-1, True) + 0.025).sqrt()
    z = u / scale
    days = z.unflatten(-1, (-1, 24))
    mean = days.mean(-1)
    wave = days.mean(-2)
    joint = z.mean(1, True).expand_as(z)
    # Low-dimensional cross-channel innovations
    lag = days.mean(-1)
    drift = lag[..., -1:] - lag[..., 0:1]
    return (
        torch.cat(
            (
                z,
                wave,
                mean * 2.0,
                0.32 * joint,
                0.24 * z.abs(),
                drift,
                z[..., -4:].mean(-1, True),
            ),
            2,
        ),
        mu,
        scale,
    )


def pred(x, w):
    g, m, a = features(x)
    v = ((g.transpose(0, 1) @ w[0]) * 0.65 + (g.transpose(0, 1) @ w[1]) * 0.35).transpose(0, 1)
    return m + a * v


def identify(X, weights, H):
    # Use two pseudo-origins, no external time index, no future labels.
    loc = []
    drift = []
    cyc = []
    for L, q in zip([48, 72], weights[:2]):
        past = X[..., :L]
        actual = X[..., L : L + 24]
        h = pred(past, q)
        err = (h - actual).mean(-1, True)
        sd = past.std(-1, keepdim=True)
        p = past.mean(-1, True)
        stay = p - actual.mean(-1, True)
        # Positive means moving towards the training level would have reduced the bias.
        fit = (
            (stay.square() - (stay - 0.20 * p).square())
            / (0.04 + sd.square() + 0.25 * stay.square())
        ).clamp(-1, 1)
        loc.append(fit)
        drift.append(err)
        cyc.append((h - actual - err).square().mean(-1, True))

    sd = X.std(-1, keepdim=True)
    b = X.unflatten(-1, (4, 24)).mean(-1)
    var = b.std(-1, keepdim=True)
    trust = ((sum(loc) * 0.5 - 0.028) * 11).sigmoid()
    # Require observable instability to override a stable main state.
    unstable = (var / (0.16 + 0.65 * sd)).clamp(0, 1)
    direction = (b[..., -1:] - b[..., -2:-1]) * (b[..., -2:-1] - b[..., -3:-2])
    confidence = torch.sigmoid(direction / (0.03 + var.square()) * 3)
    gate = trust * unstable * (0.55 + 0.45 * (1 - confidence))
    bias = (0.32 * drift[0] + 0.68 * drift[1]).clamp(-0.35, 0.35)
    noise = ((sum(cyc) * 0.5) / (0.035 + sd.square())).clamp(0, 2)
    t = torch.arange(H, device=X.device)
    extrap = torch.where(t < 336, t, 168 + t % 168)
    y = pred(X, weights[2])[..., extrap]
    return y, gate, bias, noise, confidence
