"""Delayed residual mixing with one sufficient statistic per component."""
import numpy as np
from .geometry import components, project_and_mix as blend

SOURCES = ("Dual", "R", "P", "K")
COMPONENTS = ("level", "shape")


def coefficients(stats, count):
    g = stats[..., :-1, -1]
    A = stats[..., :-1, :-1] + np.eye(3) * (0.038 * stats[..., -1:, -1:] + 1e-9)
    w = np.zeros_like(g)
    for _ in range(2):
        for i in range(3):
            v = g[..., i] - (A[..., i, :] * w).sum(-1)
            w[..., i] = np.maximum(0, w[..., i] + v / A[..., i, i])
        w *= 0.8 / np.maximum(0.8, w.sum(-1, keepdims=True))
    w *= (count / (count + 32))[None, :, None, None]
    return np.concatenate([1 - w.sum(-1, keepdims=True), w], -1)


def observe(block, truth):
    base = block[0]
    z = np.concatenate([block[1:] - base, (truth - base)[None]], 0).transpose(1, 0, 2).astype('d')
    mu, wave = components(z)
    x = np.stack([np.broadcast_to(mu, z.shape), wave], axis=1)
    err = x[:, :, -1:]
    scale = np.sqrt(0.025 + np.mean(err**2, axis=-1, keepdims=True))
    weight = 0.22 + 0.78 * scale / (0.30 * scale + np.abs(err))
    return ((x * weight) @ x.swapaxes(-2, -1)) / 12


class Feedback:
    """Store only three sampled blocks per segment until their targets arrive."""
    def __init__(self, spans, channels):
        self.tick = 0
        self.pending = {}
        self.total = np.zeros((channels, len(spans), 2, 4, 4))
        self.count = np.zeros(len(spans))
        self.schedule = [(j, b) for j, (l, h) in enumerate(spans)
                         for b in sorted({l, l + 12 * ((h-l)//24), h-12})]

    def step(self, frame, latest):
        delta = np.zeros_like(self.total)
        counts = np.zeros_like(self.count)
        for j, offset, block in sorted(self.pending.pop(self.tick, []), key=lambda item: item[:2]):
            delta[:, j] += observe(block, latest)
            counts[j] += 1
        self.total += delta
        self.count += counts
        for j, b in self.schedule:
            due = self.tick + b // 12 + 1
            self.pending.setdefault(due, []).append((j, b, frame[:, :, b:b+12].copy()))
        self.tick += 1
        return coefficients(self.total, self.count)
