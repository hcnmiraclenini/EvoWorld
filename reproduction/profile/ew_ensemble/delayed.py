"""Vectorized delayed rewards for backtesting. Only closed blocks are eligible."""

import torch


def observed(q, u, h, offline):
    # Summary stats aligned to actual availability time for each of 3 source blocks.
    t = q.t
    N = len(t)
    if offline:
        return torch.zeros(N, q.C, 9)
    origin = int(t[0])
    end = int(t[-1]) + 1
    stream = torch.zeros(end - origin + 1, q.C, 10)
    for b in sorted({u, u + ((h - u) // 24) * 12, h - 12}):
        size = int((t + b + 12 < end).sum())
        if not size:
            continue
        time = t[:size] + b + 12
        assert time[-1] < end and (time > t[:size]).all()
        y = q.x[:, t[:size, None] + torch.arange(b, b + 12)].transpose(0, 1)
        a = q.a[:size, :, b : b + 12] - y
        z = q.delta[:size, :, b : b + 12]
        m = a + z
        ea = a.mean(2)
        dm = z.mean(2)
        em = ea + dm
        za = a - ea[:, :, None]
        dz = z - dm[:, :, None]
        zm = za + dz
        l = ea.square()
        w = za.square().mean(2)
        # Weighted loss reduction, squared movement, reference energy for level and shape.
        gain = l - em.square()
        benefit = w - zm.square().mean(2)
        mae = (a.abs() - m.abs()).mean(2)
        s = (q.sc[:size, :, 0]).clamp(0.12, 2.5)
        result = torch.stack(
            (
                gain,
                dm.square(),
                l,
                benefit,
                dz.square().mean(2),
                w,
                mae * s,
                em.clamp(-2 * s, 2 * s),
                em.abs(),
                torch.ones_like(gain),
            ),
            2,
        )
        stream.index_add_(0, time - origin + 1, result)
    acc = stream.cumsum(0, dtype=torch.float64)

    def stats(width):
        j = t - origin + 1
        w = acc[j] - acc[(j - width).clamp_min(0)]
        return (w[:, :, :-1] / w[:, :, -1:].clamp_min(1)).float()

    return 0.55 * stats(max(q.day * 2, 96)) + 0.45 * stats(max(336, 7 * q.day))


def delayed(a, z, t, x, u, h):
    # Current origin t can first see the block issued at t-b-12 for lead b.
    frame = torch.zeros(len(t) + 1, a.size(1), 5)
    rev = torch.arange(12)
    for b in sorted({u, u + 12 * ((h - u) // 24), h - 12}):
        lag = b + 12
        if lag >= len(t):
            continue
        assert ((t[:-lag] + lag) == t[lag:]).all()
        y = x[:, t[:-lag, None] + b + rev].transpose(0, 1)
        e = a[:-lag, :, b : b + 12] - y
        delta = z[:-lag, :, b : b + 12]
        o = e + delta
        # Keep component rewards separate, and absolute loss in the same units as movement.
        aa = e.mean(2, True)
        bb = o.mean(2, True)
        aa1 = e - aa
        bb1 = o - bb
        stats = torch.stack(
            [
                (aa.abs() - bb.abs()).squeeze(2),
                (aa - bb).abs().squeeze(2),
                (aa1.abs() - bb1.abs()).mean(2),
                (aa1 - bb1).abs().mean(2),
                (e.abs() - o.abs()).mean(2),
            ],
            2,
        )
        frame[lag + 1 :] += stats
    curve = frame.cumsum(0, dtype=torch.float64)
    j = torch.arange(1, len(t) + 1)
    return [(curve[j] - curve[(j - W).clamp_min(0)]).float() for W in [144, 720]]


def sums(e):
    # Sum over channels. Accumulate length prefixes without recomputing shorter scores.
    d = e.double()
    per = d.sum(2)
    a = d.abs().sum((1, 2))
    b = d.square().sum((1, 2))
    c = d.unflatten(2, (-1, 12)).mean(3).square().sum((1, 2)) * 12
    return per, torch.stack([a, b, c], 1)


def score(tracker, lab, pred, y, h, valid, out):
    e = pred.double() - y.double()
    per, stat = sums(e)
    if lab in tracker:
        oldp, olds = tracker[lab]
        per += oldp
        stat += olds
    tracker[lab] = (per, stat)
    absval, sq, lv = stat.unbind(1)
    whole = per.square().sum(1) / h
    v = torch.stack([lv, sq - lv, absval, sq, whole, sq - whole], 1) / h
    out[f"{lab}_{h}"] += v[:valid].numpy()
