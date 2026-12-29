"""依据最近四天的偏移和事件状态估计每个通道的修正幅度。"""

import torch.nn.functional as F
from torch import nn
import torch


def level(x):
    return (
        x.unflatten(-1, (-1, 24))
        .mean(-1, True)
        .expand(*x.shape[:-1], x.shape[-1] // 24, 24)
        .flatten(-2)
    )


def reliable(h):
    d = h.unflatten(-1, (4, 24))
    u = d.mean(-1, True)
    w = d - u
    v = w.mean(-2)
    return v.square().mean(-1, True) / (
        v.square().mean(-1, True)
        + (w - v.unsqueeze(-2)).square().mean((-1, -2)).unsqueeze(-1)
        + 0.02
    )


class Balance(nn.Module):
    """Slow level equilibrium + fast deviation. Wave correction is projected off the constant mode each day."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(96 + 16, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(96, 64),
            nn.GELU(),
        )
        self.head = nn.Linear(64, 8 + 48)

    def forward(self, x, nb, H):
        m = x.mean(1, True)
        s = (x.var(1, correction=0, keepdim=True) + 0.04).sqrt()
        z = (x - m) / s
        d = z.reshape(-1, 4, 24)
        u = d.mean(2)
        w = d - u.unsqueeze(-1)
        n = nb.unflatten(-1, (4, 24)).mean(-1)
        n = (n - n.mean(-1, True)) / n.std(-1, keepdim=True).clamp_min(0.12)
        a = z[:, -12:].reshape(-1, 4, 3).mean(-1)
        q = self.encoder(torch.cat([z, u, a, n, d.std(-1)], -1))
        t = torch.arange(H // 24, device=x.device)[None] + 0.5
        v, fast, slow = self.head(q).split((8, 24, 24), -1)
        tau = 0.6 + 6 * v[:, 0:1].sigmoid()
        life = 2 + 14 * v[:, 1:2].sigmoid()
        early, late = torch.exp(-t / tau), torch.exp(-t / life)
        recent = 0.75 * u[:, 3:] + 0.25 * a.mean(-1, True)
        k = 0.15 + 0.8 * v[:, 2:3].sigmoid()
        mu = k * recent + v[:, 3:4].tanh() * 0.4
        equilibrium = 0.5 * v[:, 4:5].tanh()
        mid = 0.4 * v[:, 5:6].tanh()
        l = mu * early + mid * (late - early) + equilibrium * (1 - late)
        ref = w.mean(1)
        wave = ref[:, None] * (0.9 + 0.28 * v[:, 6:7, None].tanh()) + 0.55 * (
            fast[:, None] * early[:, :, None] + slow[:, None] * (1 - early[:, :, None])
        )
        wave = wave - wave.mean(-1, True)
        return m + s * (wave + l[:, :, None]).flatten(1)


def phase_masks(p, off, week):
    slot = (p[:, None] + off) % 168
    return slot % 24, week[slot // 24]


def risk(x, nb):
    # Risk of applying a standard-scale episode to a newly high-variance channel.
    span = x.amax(-1, True) - x.amin(-1, True)
    sd = x.std(-1, keepdim=True)
    recent = x[:, -12:].mean(-1, True) - x.mean(-1, True)
    near = nb[:, -12:].mean(-1, True) - nb.mean(-1, True)
    novelty = ((recent - near).abs() / (sd + 0.3)).clamp(0, 3)
    return (
        ((sd - 1.05) / 1.7).clamp(0, 1)
        * ((span - 5) / 6).clamp(0, 1)
        * (0.82 + 0.18 * torch.sigmoid(novelty * 2 - 1))
    )


class Episode(nn.Module):
    """Predict two transition probabilities, conditional height, and a reliability score per hour."""

    def __init__(self, week):
        super().__init__()
        self.register_buffer("week", week.bool())
        self.enc = nn.Sequential(
            nn.Linear(96 * 2 + 8, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(96, 80),
            nn.SiLU(),
        )
        self.score = nn.Linear(80, 2 * 24 * 5)
        self.blend = nn.Linear(80, 2)

    def forward(self, x, nb, p, H):
        dt = x.device
        b = len(x)
        idx = torch.arange(96, device=dt) - 96
        l = x.kthvalue(29, dim=-1, keepdim=True).values
        a = (x.amax(-1, True) - l).clamp_min(0.9)
        z = (x - l) / a
        w = (nb - nb.mean(-1, True)) / nb.std(-1, keepdim=True).clamp_min(0.3)
        # Align the four observed periods to future native hours before encoding.
        jj = (torch.arange(24, device=dt)[None] - p[:, None]) % 24

        def reorder(x):
            return x.view(b, 4, 24).gather(2, jj[:, None].expand(-1, 4, -1))

        old = (p[:, None] + idx) % 168
        e = reorder(z)
        g = reorder(w)
        h = self.enc(
            torch.cat(
                [
                    e.flatten(1),
                    0.18 * g.flatten(1),
                    reorder(self.week[old // 24].float()).mean(-1),
                    e.mean(-1),
                ],
                1,
            )
        )
        param = self.score(h).reshape(b, 168 - 120, 5)
        t = torch.arange(H, device=dt)
        hour, wd = phase_masks(p, t, self.week)
        lookup = hour + wd.long() * 24
        # Local conditional hour profile, smoothed across repeated observations of the same day type.
        dv = reorder(self.week[old // 24].float())
        rs = []
        for iswork in (0, 1):
            match = 0.07 + 0.93 * (dv == iswork).float()
            prof = (match * e).sum(1) / match.sum(1).clamp_min(0.45)
            rs.append(prof)
        local = torch.cat(rs, 1)
        prof = local.gather(1, lookup)
        start, stop, height, floor, trust = param.gather(
            1, lookup[:, :, None].expand(-1, -1, 5)
        ).unbind(-1)
        enter = (start - 2.1 + 1.6 * prof).sigmoid()
        leave = (stop + 0.5 - 1.8 * prof).sigmoid()
        # Linear recurrence q'=enter+(1-enter-leave)*q, exact parallel prefix.
        prev = torch.sigmoid(14 * (z[:, -1:] - 0.42))
        d = 1 - enter - leave
        u = enter
        k = 1
        while k < H:
            u = torch.cat([u[:, :k], u[:, k:] + d[:, k:] * u[:, :-k]], 1)
            d = torch.cat([d[:, :k], d[:, k:] * d[:, :-k]], 1)
            k *= 2
        occ = u + d * prev
        amp = 0.3 + 0.85 * height.sigmoid()
        lo = 0.12 + 0.16 * floor.tanh()
        out = l + a * (lo + occ * (amp - lo))
        mix = self.blend(h)
        conf = (
            trust + mix[:, 0:1] + 0.5 * torch.tanh(mix[:, 1:2]) * torch.exp(-t / 60)
        ).sigmoid()
        alt = l + a * (lo + torch.maximum(occ, torch.cat([prev, occ[:, :-1]], 1)) * (amp - lo))
        return out, occ, enter, leave, conf, lo, l, a, alt


def active(x):
    return (x.amax(-1) > 4.5) & (x.std(-1) > 1.05)


def etm(x, nb, p, main, old, step, net, ch):
    H = main.size(1)
    dt = main.device
    age = torch.arange(H, device=dt)[None] // 24 * 24 + 12
    mean = x.mean(-1, True)
    late = x[:, -12:].mean(-1, True)
    mid = x[:, -36:].mean(-1, True)
    avg = 0.5 * (late + mid)
    std = x.std(-1, keepdim=True).clamp_min(0.08)
    q = reliable(x)
    incoh = ((late - nb[:, -12:].mean(-1, True)).abs() / std).clamp(0, 4) / 4
    out = net(x, nb, H)
    recent = mean + (0.8 * late + 0.2 * mid - mean) * torch.exp(-age / 78)
    same = level(main)
    anchor = level(old)
    now = level(step)
    origin = level(out)
    # each correction is constant across the next day, or exactly zero mean over it
    daily = x.reshape(-1, 4, 24).mean(-1)
    match = (daily.std(-1, keepdim=True) / std).clamp(0, 1)

    age_gate = 1 - torch.exp(-age / 135)
    trans = age_gate * (0.14 + 0.86 * match)
    clip = ((mean.abs() - 0.65) / 1.5).clamp(0, 1)
    d = (same - mean).abs()
    discount = torch.sigmoid((d - 0.12) * 6)
    anti = (same - origin).clamp(-0.5, 0.5)
    settle = std / (std + 0.65)
    # Soft return confined to out-of-range recent levels. No universal zero-mean assumption.
    excess = (same.abs() - 1.50).relu() * same.sign()
    limit1 = (same.abs() - 1.05).relu() * same.sign()
    life_factor = age_gate * (1 - 0.55 * match)
    scale_past = (std / 0.65).clamp(0, 1)
    gate = ((mean.abs() - 1.2) / 0.8).clamp(0, 1)
    # Limit new mean reversion to what was repeatable in training, net of the base correction.

    cap = x.new_tensor(
        [
            0.17262545381543593,
            0.1264570422471172,
            0.1344800031167181,
            0.1337055777940808,
            0.430788239407337,
            0.33397558335563887,
            0.06345489357293205,
        ]
    )[ch, None]
    prior = mean.abs() * age_gate * cap
    already = (mean.sign() * (mean - same)).relu()
    available = (prior - already).relu()
    correction = -mean.sign() * available
    smooth = correction * (1 - match) * scale_past
    return dict(
        budget=correction,
        selective=correction * gate,
        liquid=correction * (0.18 + 0.82 * scale_past),
        residual=correction * clip,
        cautious=smooth,
        hard=correction * ((mean.abs() - 1.5) / 0.5).clamp(0, 1),
        excess=-excess * life_factor,
        excess2=-limit1 * life_factor,
        rare=-gate * life_factor * same,
        variable=-limit1 * life_factor * scale_past,
        defend=(avg - same) * ((mean.abs() < 1.1) & (std < 0.58)).float() * 0.50,
        stable=(anchor - same) * ((mean.abs() < 1.1) & (std < 0.58)).float(),
        still=(origin - same) * ((mean.abs() < 1.1) & (std < 0.58)).float(),
        shockonly=-age_gate * excess * scale_past,
        shrink=-age_gate * same,
        transient=-trans * same,
        shock=-clip * age_gate * same,
        quiet=-age_gate * same * (1 - match),
        oppose=anti,
        depart=(same - avg).clamp(-0.3, 0.3),
        conservative=(avg - same) * torch.exp(-d * 5) * (0.35 + 0.65 * q),
        standard=-age_gate * same * settle,
        limit=-age_gate * same * discount,
        retain=(avg - same) * torch.sigmoid((0.38 - std) * 8),
        recovery=(now - same) * torch.exp(-age / 112),
        repeat=(anchor - same) * (1 - match) * q,
        learn=origin - same,
        legacy=anchor - same,
        early=now - same,
        robust=recent - same,
        local=avg - same,
        history=mean - same,
        agreement=(avg - same) * incoh,
        balanced=(avg - same) * (0.18 + 0.62 * incoh),
        scale=(origin - same) * (0.25 + 0.75 * q),
        slope=(mean - mid) * torch.exp(-age / 180),
        wave=out - origin - main + same,
        wave_old=old - anchor - main + same,
        wave_recent=step - now - main + same,
    )


def traffic(x, nb, p, main, old, step, net):
    H = main.size(1)
    B = len(x)
    dv = x.device
    out, occ, start, exit, conf, lo, bottom, amp, sticky = net(x, nb, p, H)
    g = risk(x, nb)
    # A reference forecast reconstructed from histories of working vs quiet days.
    t = torch.arange(H, device=dv)
    lag = torch.arange(-96, 0, device=dv)
    hr, work = phase_masks(p, t, net.week)
    obs, wd = phase_masks(p, lag, net.week)
    rel = (x - bottom) / amp
    mask = (rel > 0.42).float()
    vis = mask.view(B, 4, 24).amax(-1).sum(1, True)
    high = (
        (amp - 8).div(8).clamp(0, 1)
        * ((vis - 1) / 1.5).clamp(0, 1)
        * ((mask.sum(1, True) - 3) / 6).clamp(0, 1)
    )

    # A clock for onset and exit. Estimate duration only where a peak is actually present.
    def prototype(cond, onset, duration, rng):
        hours = obs - onset
        s = cond * (hours >= -rng) * (hours <= rng + duration)
        m = s * mask
        count = s.sum(1, True) / (2 * rng + duration + 1)
        freq = m.sum(1, True)
        center = (hours * m).sum(1, True) / (freq + 1)
        event_days = (m.reshape(B, 4, 24).amax(-1).sum(1, True)).clamp_min(1)
        length = (freq + duration * 2) / (event_days + 2)
        center = (freq * center + duration * 0.5 * 7) / (freq + 7)
        l = (onset + center - 0.5 * length).clamp(onset - 1.3, onset + 1.0)
        a = (onset + center + 0.5 * length).clamp(onset + duration - 1.2, onset + duration + 1.4)
        expected = torch.sigmoid((hr - l + 0.33) * 3.2) * torch.sigmoid((a - hr - 0.32) * 1.85)
        return expected, freq, count

    morning, fm, _ = prototype(wd, 4, 4, 2)
    evening, fe, _ = prototype(wd, 13, 5, 2)
    offday, fo, _ = prototype(~wd, 9, 6, 2)
    mix = (fm + 0.6) / (fm + fe + 1.2)
    # A separate day-type prior, discounted when the observed activity is not repeatable.
    w = work.float()
    base_lead = w * (morning * mix + evening * (1 - mix)) + (1 - w) * offday * 0.88
    local = bottom + amp * (0.05 + 0.76 * base_lead)
    high_pred = (main - bottom) / amp
    prev = torch.cat([rel[:, -4:], high_pred], 1).unfold(1, 4, 1)[:, :H].amax(-1)
    falling = torch.sigmoid((prev - high_pred - 0.055) * 18) * torch.sigmoid((prev - 0.30) * 10)
    weak = torch.sigmoid((0.31 - base_lead) * 9)
    support = torch.sigmoid((0.20 - occ) * 8.0)
    suppress = -(main - bottom - 0.06 * amp).relu() * weak
    direction = high * (local - main)
    # Phase support tested within the last four cycles. Shrink singletons, allow recurring events to end.
    match = obs[:, None, :] == torch.arange(24, device=dv)[None, :, None]
    hist = rel[:, None, :]
    templates = []
    rep = []
    for iswork in (0, 1):
        ok = match & (wd[:, None, :] == iswork)
        n = ok.sum(-1)
        count = ((hist > 0.38) * ok).sum(-1)
        agree = ((hist.clamp(0, 1) * ok).sum(-1) + 0.12) / (n + 0.5)
        templates.append(agree)
        rep.append(((count - 0.35).clamp_min(0) / n.clamp_min(1)).clamp(0, 1))
    refidx = hr + work.long() * 24
    local1 = torch.cat(templates, 1).gather(1, refidx)
    seen = torch.cat(rep, 1).gather(1, refidx)
    # The exit decision discounts unsupported repeats. No observed future enters the recursion.
    repeated = high * torch.sigmoid(10 * (fm / (fm + fe + 1) - 0.6))

    rtr = high * torch.sigmoid((amp - 15) / 2)
    haz = (0.35 + 0.65 * exit) * torch.sigmoid((0.32 - occ) * 7)
    no_support = torch.sigmoid((0.26 - seen) * 10)
    clear = -(main - bottom - 0.04 * amp).relu()
    after = falling * no_support * haz * clear

    # Approximate conditional survival of an ongoing pulse after its typical duration.
    def window(b, e):
        return torch.sigmoid((hr - b + 0.25) * 3.4) * torch.sigmoid((e - hr - 0.25) * 2.2)

    pulse = 0.87 * window(4, 8.8)
    blackout = 0.73 * window(9, 16)
    late = 0.82 * window(13, 17.5)
    friday = torch.div((p[:, None] + t) % 168, 24, rounding_mode="floor") == 1
    revised = w * (pulse * mix + late * (1 - mix)) + (1 - w) * blackout
    hybrid = 0.72 * revised + 0.28 * local1
    theory = bottom + amp * (0.012 + hybrid)
    taper = torch.exp(-t / 220)
    stress = high * torch.sigmoid((vis - 1.65) * 2.0)
    veto = clear * no_support * torch.sigmoid((0.15 - revised) * 13)
    # Reliable repeated event vs a compact, rare one. Let supported episodes last.
    occurrence = mask.mean(-1, True)
    isolated = (1 - vis / 4).clamp(0, 1)
    sparse = ((0.22 - occurrence) / 0.18).clamp(0, 1)
    trusted = repeated * torch.sigmoid((amp - 12) / 2)
    morning_drift = trusted * (theory - main)
    nopeak = high * torch.sigmoid((0.15 - base_lead) * 12)
    uncertain = (0.35 + 0.65 * haz) * no_support
    residual = clear * falling * (0.35 + 0.65 * exit)
    block = high * falling * torch.sigmoid((0.18 - revised) * 16)
    return dict(
        persist=morning_drift,
        trust=morning_drift * (0.3 + 0.7 * conf),
        sustain=repeated * (theory - main) * (0.5 + 0.5 * exit),
        retire=nopeak * residual,
        horizon=residual * nopeak * taper,
        doubt=high * residual * uncertain,
        lack=high * residual * sparse,
        alone=g * residual * isolated,
        weakpeak=g * residual * no_support * sparse,
        offpulse=block * clear * (0.25 + 0.75 * exit),
        pulse=high * (theory - main),
        spike=rtr * (theory - main),
        repeat=repeated * (theory - main),
        memory=high * (bottom + amp * local1 - main),
        end=g * after,
        expiry=high * after,
        endclock=high * falling * veto,
        hardstop=stress * veto,
        safe=high * veto * haz,
        reset=high * haz * (theory - main),
        schedule=high * torch.where(friday, 0.54, 0.97) * (theory - main),
        earlystop=high * falling * veto * taper,
        peak=high * F.relu(theory - main) * seen,
        restart=high * F.relu(theory - main),
        decay=high * (theory - main) * taper,
        learned_end=high * falling * suppress * (0.3 + 0.7 * exit),
        learn=g * (out - main),
        confidence=g * (0.25 + conf) * (out - main),
        stay=g * (sticky - main),
        rollback=g * (old - main),
        early=g * (step - main),
        clock=direction,
        exit=high * falling * suppress,
        onset=high * suppress,
        prob=g * suppress * (0.5 * exit + 0.5 * support),
        mixed=high * (0.64 * local + 0.36 * out - main),
        neural=high * (out - main),
    )


def changes(n, x, nb, p, stack, net, ch):
    return traffic(x, nb, p, *stack, net) if n == "Traffic" else etm(x, nb, p, *stack, net, ch)


def combine(d, weights):
    return sum(v * weights[k] for k, v in d.items() if k in weights)
