"""Online Dual. No target argument, test-set scores or archived predictions."""

from collections import deque
from pathlib import Path
import numpy as np
import torch
from .experts import Experts
from .selector import Selector, providers
from .calibration import annual, context
from .feedback import combine
from .corrections import metrics

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"


class Window:
    """Rolling sum on timestamps, including a zero row when no block closed."""

    def __init__(self, span, channels, width):
        self.items = deque()
        self.total = torch.zeros(channels, width, dtype=torch.float64)
        self.span = span

    def push(self, frame):
        if len(self.items) == self.span:
            self.total -= self.items.popleft()
        self.items.append(frame)
        self.total += frame
        return self.total


class ClosedBlocks:
    """Two independent statistics for trust gates and the Safe pathway."""

    def __init__(self, d, spans):
        self.spans = spans
        self.c = d.c
        self.level = {
            u: [Window(w, d.c, 10) for w in (max(96, 2 * d.day), max(336, d.week))]
            for u, h in spans
        }
        self.safe = {u: [Window(w, d.c, 5) for w in (144, 720)] for u, h in spans}

    def update(self, history, journal):
        observed, local, pooled = {}, {}, {}
        truth = history[-12:].T
        for u, h in self.spans:
            values = torch.zeros(self.c, 10)
            changes = torch.zeros(self.c, 5)
            for b in sorted({u, u + 12 * ((h - u) // 24), h - 12}):
                age = b + 12
                if len(journal) < age:
                    continue
                preds, delta, scale = journal[-age]
                error = preds["A"][:, b : b + 12] - truth
                z = delta[:, b : b + 12]
                em = error + z
                ea, dm = error.mean(1), z.mean(1)
                ma = ea + dm
                za = error - ea[:, None]
                dz = z - dm[:, None]
                zm = za + dz
                level = ea.square()
                wave = za.square().mean(1)
                diff = (error.abs() - em.abs()).mean(1)
                s = scale.clamp(0.12, 2.5)
                values += torch.stack(
                    (
                        level - ma.square(),
                        dm.square(),
                        level,
                        wave - zm.square().mean(1),
                        dz.square().mean(1),
                        wave,
                        diff * s,
                        ma.clamp(-2 * s, 2 * s),
                        ma.abs(),
                        torch.ones_like(ea),
                    ),
                    1,
                )
                mb = em.mean(1)
                wb = em - mb[:, None]
                changes += torch.stack(
                    (
                        ea.abs() - mb.abs(),
                        (ea - mb).abs(),
                        (za.abs() - wb.abs()).mean(1),
                        (za - wb).abs().mean(1),
                        diff,
                    ),
                    1,
                )
            sums = [w.push(values) for w in self.level[u]]
            short, long = [(a[:, :9] / a[:, 9:].clamp_min(1)).float() for a in sums]
            observed[u] = (0.55 * short + 0.45 * long)[None]
            local[u] = [w.push(changes).float()[None] for w in self.safe[u]]
            pooled[u] = [s.double().mean(1, True).float() for s in local[u]]
        return observed, local, pooled


class EvoWorldDual:
    """Single sequential stream. History and returned forecasts use original units.

    Use start() with a full real prefix once, then update() with one new observation.
    One instance per active sequence. Model parameters are never trained online.
    """

    def __init__(self, task, weights=WEIGHTS, policy="Dual"):
        self.experts = Experts(task, Path(weights))
        self.task = task
        self.policy = policy
        self.horizons = self.experts.hs
        self.c = self.experts.d.c
        self.names = providers(self.experts.p["annual"])
        self.first = self.experts.p["cold_start"]
        self.started = False
        self._reset()

    def _reset(self):
        self.selector = Selector(self.horizons, self.names, self.policy)
        spans = [(r["u"], r["h"]) for r in self.experts.p["trust"]]
        self.blocks = ClosedBlocks(self.experts.d, spans)
        self.journal = deque(maxlen=max(self.horizons))

    def _input(self, values, shape):
        raw = torch.as_tensor(np.array(values, dtype=np.float32, copy=True))
        if tuple(raw.shape) != shape or not torch.isfinite(raw).all():
            raise ValueError(f"Expected finite observations with shape {shape}")
        return raw

    @torch.inference_mode()
    def start(self, history):
        """Reset feedback at the end of the prefix and issue the first forecast."""
        if len(history) < self.first:
            raise ValueError(f"History must cover at least {self.first} aligned rows")
        self.raw = self._input(history, (len(history), self.c))
        self.started = False
        self._reset()
        self.states = self.experts.states(self.raw, len(self.raw))
        result = self._issue()
        self.started = True
        return result

    @torch.inference_mode()
    def update(self, observation):
        """Consume the next real row, mature old errors and issue a new forecast."""
        if not self.started:
            raise RuntimeError("Call start(history) first")
        row = self._input(observation, (self.c,))
        self.started = False
        self.states = self.experts.advance(self.states, self.raw[-96])
        self.raw = torch.cat((self.raw, row[None]), 0)
        result = self._issue()
        self.started = True
        return result

    def _issue(self):
        model = self.experts
        d = model.d
        t = len(self.raw)
        x = (self.raw - model.p["mu"]) / model.p["std"]
        # No observations from t or later exist in this instance.
        idx = self.selector.i + 1
        complete = {}
        for h in self.horizons:
            if idx < h:
                continue
            forecasts = self.journal[-h][0]
            truth = x[-h:].T.double()
            scores = torch.cat(
                [metrics((forecasts[k][:, :h] - truth)[None])[:, :4] for k in self.names]
            )
            complete[h] = (idx - h, scores.numpy())
        self.choice = self.selector.step(complete)
        rewards = self.blocks.update(x, self.journal)
        i = torch.tensor([t])
        a = model.primary(self.raw, x, i, [s[None] for s in self.states])
        z, median, absolute = model.other(x, i, a)
        q = context(d, a, z)
        pieces = list(combine(model, q, (0, d.c), *rewards, annual(d)))
        bank = {"Median": median[0], "Absolute": absolute[0]}
        for k in self.names:
            if k not in bank:
                bank[k] = torch.cat([part[k][0] for _, _, part in pieces], -1)
        if not all(torch.isfinite(v).all() for v in bank.values()):
            raise ArithmeticError("Invalid candidate forecast")
        self.journal.append((bank, z[0], q.sc[0, :, 0]))
        self.origin = t
        self.standardized = bank[self.choice].T.numpy().copy()
        return self.standardized * model.p["std"].numpy() + model.p["mu"].numpy()
