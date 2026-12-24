"""沿训练图传播有延迟的历史证据，并在预测曲线上校正高峰。"""

import torch
from .features import grouper


def profile(n):
    return n in ["Traffic", "PEMS08"]


def delayed(d, i, x, graph):
    b, c, L = x.shape
    src, delay, w = graph["src"], graph["delay"], graph["weight"]
    steps = torch.arange(1, int(12) + 1, device=x.device)
    ind = (L - delay[:, :, None] + steps - 1).clamp_max(L - 1)
    # history-only arrivals, no future imputation or labels

    vals = x[:, src[:, :, None], ind]
    prior = x[:, src, (L - delay - 3).clamp_min(0)]
    evidence = (vals - prior[..., None]).clamp(-4, 4)
    atten = torch.exp(-0.17 * (steps - delay[:, :, None]).clamp_min(0).float())
    msg = (evidence * w[None, :, :, None] * atten[None]).sum(2)
    return msg


def events(d, i, h, graph):
    x = d.x[i[:, None] + d.lag].transpose(1, 2).contiguous()
    B, C, L = x.shape
    dt = x.device
    t = torch.arange(h, device=dt)
    fut = (d.idx[i, None] + t) % len(d.tab)
    table = d.tab[fut].transpose(1, 2)
    tab0 = d.tab[(d.idx[i, None] + d.lag) % len(d.tab)].transpose(1, 2)
    r = x - tab0
    hist = x[..., -3:].mean(-1, True)
    msg = delayed(d, i, r, graph)
    age = (t + 1).float()
    after = msg[..., t.clamp_max(11)] * torch.exp(-(age - 12).clamp_min(0) / 5)
    rough = hist - x[..., -12:-3].mean(-1, True)
    # Activity prior is learned without thresholds fit to a specific sensor.

    scale = x.std(-1, keepdim=True, correction=0)
    th = graph["t"][None, :, None]
    if d.n == "Traffic":
        # Same-hour evidence from the four observed days. The phase is inferred from 96 past samples.
        high = grouper(d.tab)
        g = high[fut // 24]
        ix = t[:, None] % 24 + torch.arange(4, device=dt) * 24
        histday = high[((d.idx[i, None] + d.lag) % 168) // 24]
        same = g[:, :, None] == histday[:, ix]
        count = same.float().sum(2)
        w = same.float() / (count[..., None].clamp_min(1.0))
        # Explicitly avoid circular use of endpoint predictions.
        phase_shift = r[..., ix]
        aligned = table + (phase_shift * w[:, None]).sum(-1)
        uncond = table + phase_shift.mean(-1)
        all_peak = (x - 1.0).relu().amax(-1, True)
        active = (scale - 1.4).clamp(0, 1) * (all_peak / 6).clamp(0, 1)
        # Same conditional profile with a one-hour tolerance for phase noise.
        den = 0.15 * (r.roll(-1, -1) + r.roll(1, -1)) + 0.70 * r
        smooth = table + (den[..., ix] * w[:, None]).sum(-1)
        strength = (count[:, None] / 2).clamp(0, 1)
        observed = 0.64 * smooth + 0.36 * aligned
        paired = (0.18 + 0.82 * strength) * observed + (0.82 - 0.82 * strength) * uncond
        paired = torch.where(count[:, None] > 0, paired, uncond)
        # Dynamic donor signal: matched neighbor innovations and their delays.
        # Inform the peak time when local evidence is sparse.

        new = (graph["template"][fut // 24, fut % 24])[:, None]
        donor = table + new * all_peak
        alt = 0.5 * uncond + 0.5 * donor
        estimate = torch.where(count[:, None] > 0, observed, alt)
        # transport a normalized same-hour excess along directed edges at learned lags
        prior = (r / (scale + 0.3)).reshape(B, C, 4, 24).mean(2)
        src, lag, weight = graph["src"], graph["delay"], graph["weight"]
        shift = (torch.arange(24, device=dt)[None, None, :] - lag[:, :, None]) % 24
        route = (prior[:, src[:, :, None], shift] * weight[None, :, :, None]).sum(2)
        dynamic = route[..., t % 24] * scale
        recent = r[..., -2:].mean(-1, True) * torch.exp(-age / 8.0)
        # A recurrence gate needs multiple peaks within the past four days.
        # Map a peak from the daily active clock to the low-activity clock and back.
        hour = (d.idx[i, None] + d.lag) % 24
        highstate = histday[:, None]

        strength0 = (x - th).relu()
        typ = (all_peak * 0.56).clamp_min(2.0)
        event = (strength0 >= typ).float()
        occurs = event.sum(2, True)
        repeat = (occurs / 8).clamp(0, 1) * ((all_peak - 5.0) / 10).clamp(0, 1)
        intensity = (strength0.square().sum(2, True) / (strength0.sum(2, True) + 0.1)).clamp_min(
            0.01
        )
        morning, quiet = graph["clock"]
        tau = (fut % 24)[:, None]

        def mode(mask, prior):
            ws = event * mask
            count0 = ws.sum(-1, True)
            # first moment only in the dominant half of each activity cycle
            peak = ((ws * hour[:, None]).sum(-1, True) + prior * 4) / (count0 + 4)
            return peak, count0

        morning_peak, nh = mode(highstate * (hour[:, None] < 12), morning)
        quiet_peak, nl = mode((~highstate) * (hour[:, None] >= 6) * (hour[:, None] < 19), quiet)
        center = torch.where(g[:, None], morning_peak, quiet_peak)
        sig = torch.where(g[:, None], 1.8, 2.35)
        pulse = intensity * torch.exp(-0.5 * ((tau - center) / sig) ** 2)
        pulse2 = all_peak * torch.exp(-0.5 * ((tau - center) / sig) ** 2)
        # Train-only system clock, match to local donors using the last observed peak phase.
        netwave = graph["pattern"][fut // 24, fut % 24][:, None]
        prior1 = all_peak * torch.sigmoid((netwave - 0.13) * 7)
        systematic = repeat * active
        return [
            active * (estimate - table),
            active * (paired - table),
            active * (uncond - table),
            active * (donor - table),
            active * dynamic,
            after,
            after * (hist > th).float(),
            recent,
            rough.clamp(-2, 2) * torch.exp(-age / 6.0),
            systematic * (observed - table),
            systematic * (paired - table),
            systematic * pulse,
            systematic * pulse2,
            systematic * prior1,
            systematic * dynamic,
            systematic * torch.ones_like(table),
        ], systematic
    # 5-minute sensor streams. A short pulse and a sustained plateau use distinct state decay.
    tail = (x[..., -4:].mean(-1, True) - th).relu()
    level = (x[..., -8:].mean(-1, True) - th).relu()
    plateau = (x[..., -12:] > th).float().mean(-1, True)
    gate = ((hist - th) / 2).clamp(0, 1)
    huge = ((hist - th - 1.0) / 3).clamp(0, 1)

    trend = (x[..., -5:].mean(-1, True) - x[..., -16:-5].mean(-1, True)).clamp(-3.0, 3.0)
    vel = trend * (age / 10) * torch.exp(-age / 18)
    recent = r[..., -4:].mean(-1, True) * torch.exp(-age / 18.0)
    # Propagate sustained excess with local network activity and bounded velocity
    local = x[..., -4:].mean(-1, True)
    prob = ((local - th - 1.0) / 3).clamp(0, 1) * plateau

    # Diffuse activity envelope learned from the aggregate reference day

    env = d.tab.mean(1)
    scale_env = (env - env.min() + 0.35) / (env.max() - env.min() + 0.35)
    now = scale_env[(d.idx[i] - 1) % len(env)][:, None, None]
    target = scale_env[fut][:, None]
    extrap = target / now.clamp_min(0.24)
    net_ratio = ((target - now) * 2).clamp(-0.8, 0.8)
    return [
        after,
        after * gate,
        vel,
        vel * gate,
        recent,
        recent * gate,
        huge * (hist - table),
        huge * vel,
        huge * (table - x[..., -1:]),
        huge * torch.exp(-age / 32) * level,
        plateau * (hist - table),
        tail * torch.exp(-age / 12),
        delta_wave(table, tab0) * gate,
        prob * level * net_ratio,
        prob * level * (extrap - 1).clamp(-0.8, 0.8),
        prob * (hist + vel),
        prob * after,
        prob * (hist - table) * torch.exp(-age / 56.0),
    ], prob


def delta_wave(table, tab0):
    return table - tab0[..., -1:]


def vectors(d, i, h, graph):
    vs, gate = events(d, i, h, graph)
    vs += [
        gate.expand_as(vs[0]),
        gate
        * d.tab[(d.idx[i, None] + torch.arange(h, device=d.x.device)) % len(d.tab)].transpose(
            1, 2
        ),
    ]
    return vs, gate


def terms(d, vs, gate, pred):
    # Two gates to subtract the matching part of the normal readout
    return vs + [gate * pred]


def apply(d, i, h, pred, graph, coeff, off=False):
    if not profile(d.n):
        return pred
    vs, gate = vectors(d, i, h, graph)
    out = []
    for arm in range(pred.shape[2]):
        q = pred[:, :, arm]
        v = terms(d, vs, gate, q)
        add = torch.zeros_like(q)
        for j, f in enumerate(v):
            if off and j in ([4, 5, 6, 14] if d.n == "Traffic" else [0, 1, 16]):
                continue
            add = add + coeff[j] * f
        out.append(q + add)
    return torch.stack(out, 2)
