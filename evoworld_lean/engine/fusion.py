"""Frozen post-processing of the backbone and the three memory seeds."""

import torch

from .base import HORIZONS
from .base.features import PER, hist


def blocks(n):
    hs = list(HORIZONS[n])
    return list(zip([0] + hs[:-1], hs))


def mix(o, z, alpha, lev):
    if not alpha:
        return o
    v = z - o
    if lev:
        v = v.unflatten(-1, (-1, 12)).mean(-1).repeat_interleave(12, -1)
    return o + alpha * v


def oldref(n, x, i, L, days):
    period = days * PER[n]
    lead = torch.arange(-96, L, device=x.device)
    lag = (lead + 96) % period - 96 - period
    assert int(lag.max()) < -96 and int(i[0]) + int(lag.min()) >= 4 * period
    # The latest five observed values of each phase, all outside the recent 96.
    j = i[:, None] + lag
    vals = torch.stack([x[j - k * period].transpose(1, 2) for k in range(5)], 0)
    ref = 0.5 * (vals.median(0).values + vals.mean(0))
    offset = x[i[:, None] + lead[:96]].mean(1).unsqueeze(-1) - ref[..., :96].mean(-1, True)
    return ref[..., 96:], offset


def adjust(v, kind, clip, gain, o, z):
    delta = z[0] - v
    if kind == 1:
        delta = delta + z[1]
    if kind == 2:
        q = delta.unflatten(-1, (-1, 12))
        delta = (q - q.mean(-1, True)).flatten(-2)
    if clip:
        delta = delta.clamp(-0.6, 0.6)
    return v + gain * delta


def blend_segments(sel, cur, n, s=""):
    parts = []
    for (u, h), (k, w, l) in zip(blocks(n), sel["P"]):
        o = cur["O"][..., u:h]
        part = mix(o, cur[k + s][..., u:h] if k != "O" else o, w, l)
        parts.append(part)
    return torch.cat(parts, -1)


def enhanced(n, x, i, cur, sel, rules):
    needed = {v[0] for a in "OP" for v in rules[a] if v[0]}
    refs = {a: oldref(n, x, i, max(HORIZONS[n]), a) for a in needed}
    out = {"O": cur["O"], "P": blend_segments(sel, cur, n)}
    # The original experiment also logged each seed separately. Dual uses their mean.
    for arm in ("O", "P"):
        parts = []
        for (u, h), (period, k, clip, w) in zip(blocks(n), rules[arm]):
            v = out[arm][..., u:h]
            if period:
                z, m = refs[period]
                v = adjust(v, k, clip, w, None, (z[..., u:h], m))
            parts.append(v)
        out["X" + arm] = torch.cat(parts, -1)
    return torch.cat([out[k][..., u:h] for (u, h), k in zip(blocks(n), rules["pick"])], -1)


def calibrated_candidates(api, i, joint, only, keys):
    r = api.runtime
    b = r.base
    H = r.h
    past = hist(r.x, i)
    state = api._read_state(i, past, H)
    res = {"O": api._calibrate(past, state)}
    netf = b.net.forward
    if "FP" in keys or "EP" in keys:
        raw = netf(b.d.inputs(i, H), True)
    for s in range(3):
        if keys != {"RP"}:
            y = joint[s, "P"]
            diff = y - joint[s, "B"]
        if "FP" in keys or "EP" in keys:
            b.net.forward = lambda *args, **kwargs: (raw[0], y, raw[2])
            try:
                early = api._read_state(i, past, H)
            finally:
                b.net.forward = netf
        for k in keys:
            if k == "DP":
                v = state + diff
            elif k == "FP":
                v = early + 0.5 * diff
            elif k == "RP":
                v = state + only[s, "P"]
            elif k == "EP":
                v = early
            else:
                raise ValueError(k)
            res[k + str(s)] = api._calibrate(past, v)
    for k in keys:
        res[k] = sum(res[k + str(s)] for s in range(3)) / 3
    return res
