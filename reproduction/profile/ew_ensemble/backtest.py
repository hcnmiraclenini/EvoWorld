"""Backtest all origins. Candidate histories are calculated before evaluating the selector."""

import numpy as np
import torch
from pathlib import Path
from .calibration import annual, context
from .delayed import observed, delayed, score
from .feedback import combine
from .selector import Selector, providers


class Replay:
    def __init__(self, model, raw, first, files):
        self.model = model
        d = self.d = model.d
        d.x = ((raw - model.p["mu"]) / model.p["std"]).T.contiguous()
        d.N = len(raw)
        d.ids = torch.arange(first, d.N - min(model.hs) + 1)
        self.files = [Path(p) for p in files]
        self.a = [np.load(p, mmap_mode="c") for p in self.files]
        self.z = [np.load(p.with_suffix(".delta.npy"), mmap_mode="c") for p in self.files]
        if sum(map(len, self.a)) != len(d.ids) or any(
            x.shape != z.shape for x, z in zip(self.a, self.z)
        ):
            raise ValueError("Invalid shard coverage")
        self.bank = annual(d)
        self.names = providers(model.p["annual"])
        self.spans = [(k["u"], k["h"]) for k in model.p["trust"]]

    def read(self, l, r):
        return [torch.from_numpy(np.concatenate([x[:, l:r] for x in v])) for v in (self.a, self.z)]

    def pool_sum(self, lr):
        d = self.d
        lo, hi = lr
        sums = {}
        for l in range(lo, hi, 10):
            r = min(l + 10, hi)
            a, z = self.read(l, r)
            for u, h in self.spans:
                for j, y in enumerate(delayed(a, z, d.ids, d.x[l:r], u, h)):
                    sums[u, j] = sums.get((u, j), 0) + y.double().sum(1, True)
        return sums

    def merge(self, parts):
        self.pool = {
            u: [(sum(p[u, j] for p in parts) / self.d.c).float() for j in range(2)]
            for u, _ in self.spans
        }

    @torch.inference_mode()
    def channel_scores(self, lr):
        l0, r0 = lr
        d = self.d
        out = {}
        cap = max(1, 4300000 // (len(d.ids) * d.h))
        for _, h in self.spans:
            for name in self.names:
                if name not in ("Median", "Absolute"):
                    out[name + "_" + str(h)] = np.zeros((int((d.ids + h <= d.N).sum()), 6))
        for l in range(l0, r0, cap):
            r = min(l + cap, r0)
            a, z = self.read(l, r)
            q = context(d, a, z, l, r)
            stats = {u: observed(q, u, h, False) for u, h in self.spans}
            loc = {u: delayed(a, z, d.ids, d.x[l:r], u, h) for u, h in self.spans}
            tracker = {}
            for u, h, candidates in combine(
                self.model, q, (l, r), stats, loc, self.pool, self.bank
            ):
                valid = int((d.ids + h <= d.N).sum())
                y = d.x[l:r, (d.ids[:, None] + torch.arange(u, h)).clamp_max(d.N - 1)].transpose(
                    0, 1
                )
                for k, p in candidates.items():
                    if k in self.names:
                        score(tracker, k, p, y, h, valid, out)
        return out

    def collect(self, parts):
        fixed = []
        for path in self.files:
            with np.load(path.with_suffix(".fixed.npz")) as f:
                fixed.append(dict(f))
        stats = {}
        for _, h in self.spans:
            values = []
            for name in self.names:
                key = name + "_" + str(h)
                if name in ("Median", "Absolute"):
                    values.append(np.concatenate([p[key] for p in fixed]))
                else:
                    values.append(sum(p[key] for p in parts) / self.d.c)
            stats[h] = np.stack(values, axis=1)
        return stats


def route(names, stats, policy="Dual"):
    router = Selector(sorted(stats), names, policy)
    choices = []
    for tick in range(len(stats[min(stats)])):
        matured = {h: (tick - h, z[tick - h, :, :4]) for h, z in stats.items() if tick >= h}
        choices.append(names.index(router.step(matured)))
    selected = {h: z[np.arange(len(z)), choices[: len(z)]] for h, z in stats.items()}
    return selected, [names[j] for j in choices]
