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
