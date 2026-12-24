"""R, P and K long-context forecasts, frozen at export."""

import numpy as np


def fit_year(y, d):
    """Fit once per channel, using only the verified training prefix."""
    a = len(y)
    t = np.arange(a) * (2 * np.pi / (365.25 * d))
    if a < d * 350:
        return None
    U = np.column_stack([np.ones(a), np.sin(t[:a]), np.cos(t[:a])])
    w = np.linalg.lstsq(U, y[:a], rcond=None)[0]
    r2 = 1 - np.var(y[:a] - U @ w) / max(np.var(y[:a]), 0.00001)
    return w[1], w[2], np.clip((r2 - 0.4) / 0.28, 0, 1)


def decompose(y, d, H, fit):
    """One seasonal baseline and one residual shared by all three references."""
    n = len(y) + H
    if fit is None:
        return y, np.zeros(n, dtype="f")
    a, b, scale = fit
    t = np.arange(n) * (2 * np.pi / (365.25 * d))
    yr = ((np.sin(t) * a + np.cos(t) * b) * scale).astype("f")
    return y - yr[:len(y)], yr


def windows(y, ids, w):
    assert min(ids) >= w and max(ids) <= len(y)
    return np.lib.stride_tricks.sliding_window_view(y, w)[ids - w]


def context(y, t, d, H):
    week = d * 7
    L = min(week * 2, 2016)
    short = windows(y, t, 96)
    lo = windows(y, t, L)
    mean = lo.mean(-1, keepdims=True)
    sd = np.sqrt(lo.var(-1, keepdims=True) + 0.025)
    u = windows(y, t, 720)

    # Include recent details, 6-step summaries, old high-frequency periodic evidence.
    def z(x):
        return ((x - mean) / sd).clip(-5, 5)

    days = windows(y, t, 7 * d).reshape(len(t), 7, d).mean(1)
    weeks = 0.5 * (windows(y, t, week) + windows(y, t - week, week))

    def pooled(v):
        k = max(1, v.shape[1] // 120)
        k = next(i for i in range(k, k + 24) if v.shape[1] % i == 0)
        return v.reshape(len(t), -1, k).mean(-1)

    F = np.concatenate(
        (
            z(short),
            1.4 * z(u.reshape(len(t), 120, 6).mean(-1)),
            z(pooled(days)),
            z(pooled(weeks)),
            z(pooled(lo)),
            mean * 0.2,
        ),
        1,
    )
    lead = np.arange(H)
    ref = 0.50 * days[:, lead % d] + 0.25 * weeks[:, lead % week] + 0.25 * mean
    return F, ref, sd


def seasonal_features(u, t, d):
    # One target per origin or a grid of targets. Nothing beyond t-1.
    t = np.asarray(t)
    w = 7 * d

    c = np.pad(u.cumsum(dtype="d"), (1, 0))

    def run(k):
        return ((c[t] - c[t - k]) / k).astype("f")

    anchor = run(w)
    x = [u[t - 1], run(6), run(24), run(d), run(3 * d), run(2 * w), run(4 * w)]
    assert t.min() >= 4 * w and t.max() <= len(u)
    return np.stack([v - anchor for v in x], -1), anchor


def bank(u, yr, t, d, hs, shared, personal, K):
    H = hs[-1][1]
    f, b, sc = context(u, t, d, H)
    season = yr[t[:, None] + np.arange(H)]
    R = b + sc * (f @ shared) + season
    P = np.empty_like(R)
    # Compute the same coefficients as seasonal_features without repeating slow features.
    w = d * 7
    slow, m = seasonal_features(u, t, d)
    for j, (l, h) in enumerate(hs):
        v = personal[j]
        P[:, l:h] = (m + slow[:, :7] @ v[:7])[:, None]
        for per, k, count in ((d, 7, 7), (w, 10, 4)):
            ix = t[:, None] + np.arange(l, h) % per - per
            basis = np.zeros(len(u), dtype="f")
            for r in range(count):
                coef = v[k + 2] / count + (v[k + 1] * 0.5 if r < 2 else 0) + (v[k] if r == 0 else 0)
                basis[r * per :] += coef * u[: len(u) - r * per]
            P[:, l:h] += basis[ix] - v[k : k + 3].sum() * m[:, None]
    f, m, s = patches(u, t, d)
    residual = (f @ K[0]) @ K[1] if isinstance(K, tuple) else f @ K
    return R, P + season, m + s * residual + season


def patches(x, i, d):
    w = 7 * d
    center = windows(x, i, w).mean(1, keepdims=True)
    scale = np.sqrt(windows(x, i, w).var(1, keepdims=True) + 0.04)

    def pool(k, width):
        a = windows(x, i, k * width).reshape(len(i), k, width).mean(-1)
        return ((a - center) / scale).clip(-4, 4)

    f = np.concatenate(
        (pool(24, 1), pool(24, 4), pool(48, 12), pool(28, d), pool(28, max(1, w // 28))), 1
    )
    return f, center, scale
