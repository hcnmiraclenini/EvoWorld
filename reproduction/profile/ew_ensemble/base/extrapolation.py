"""R6 的长程读出。按 96 点对齐日相位，或逐日修正预测水平。"""

import torch
from .calibration import slowfields, day
from .student import correction


def aligned(X, earlier, params, cfg, limit=336):
    # R5 used a 168-slot wrap in both regression and teacher branches.
    # Use a same-time-of-day wrap for a 96-samples/day task.
    d = slowfields("ETTm2", X, earlier, params)
    H = earlier.shape[-1]
    t = torch.arange(H, device=X.device)
    aligned = torch.where(t < limit, t, limit - 96 + (t - limit) % 96)
    wave = earlier - day(earlier, 48)
    anchor = d["swing"] + wave
    d["swing"] = anchor[..., aligned] - wave
    d["unify"] = d["unify"][..., aligned]
    return earlier + sum(d[k] * v for k, v in cfg.items() if v)


def level_terms(X, y, limit):
    # Preserve the first limit steps. Continue only the part of the last level
    # estimate supported by the daily means and by recent changes.
    H = y.size(2)
    dev = X.device
    n = (H - limit) // 24
    recent = y[:, :, :limit].unflatten(-1, (-1, 24)).mean(-1)
    level = y[:, :, limit:].unflatten(-1, (-1, 24)).mean(-1)
    dayhist = X.unflatten(-1, (4, 24)).mean(-1)
    sd = (X.var(-1, keepdim=True) + 0.012).sqrt()
    volatility = dayhist.std(-1, keepdim=True)
    m = X.mean(-1, True)
    u = dayhist[..., -1:]
    steady = 1 / (1 + (volatility / (0.065 + 0.38 * sd)).square())
    mobility = (sd / (sd + 0.4)).square()
    ref = recent[..., -4:].mean(-1, True)
    d = recent[..., -2:].mean(-1, True) - recent[..., -4:-2].mean(-1, True)
    tail = 1 - torch.exp(-torch.arange(1, n + 1, device=dev) / 2.5)
    hold = (m - level) * steady
    pull = -m.clamp(-1.6, 1.6) * mobility * (1 - steady) / (1 + (m / (0.3 + sd)).square())
    return dict(
        flat=ref - level,
        steady=hold,
        recent=(u - level) * steady,
        trend=d.clamp(-0.3, 0.3) * tail,
        anchor=pull * tail,
        adjust=(ref - m) * tail,
        rollback=(m - ref) * mobility * tail,
    )


def level(X, y, cfg, limit=336):
    if y.size(-1) <= limit or not cfg:
        return y
    d = level_terms(X, y, limit)
    change = sum(v * d[k] for k, v in cfg.items()).clamp(-0.19, 0.19)
    return torch.cat([y[..., :limit], y[..., limit:] + change.repeat_interleave(24, -1)], -1)


def apply6(n, X, earlier, y, params, cfg, settings, model=None):
    if n == "ETTh2":
        return y + settings["gain"] * correction(X, y, model)
    if n == "ETTm2":
        return aligned(X, earlier, params, cfg)
    return level(X, y, settings["level"])
