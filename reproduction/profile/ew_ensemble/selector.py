"""Sequential trajectory selection. The only input is the loss of completed forecasts."""

from collections import deque
import numpy as np


def providers(year):
    power = dict(zip(year["ids"], year["power"]))
    chosen = [int(k) for k, choices in year["policy"].items() if any(c[-1] for c in choices)]
    use = bool(chosen) and all(power[k] >= 2 / 3 for k in chosen)
    names = ["A", "AnnualM" if use else "M", "Median", "Absolute", "Safe", "Trust", "Full", "Local"]
    return names + ["AnnualSafe", "M"] if use else names


class Selector:
    """Call once per observation. Each entry h is (issue index, [candidate,4] losses)."""

    def __init__(self, horizons, names, policy="Dual"):
        if policy not in ("FirstLag", "Dual"):
            raise ValueError("policy must be FirstLag or Dual")
        self.horizons = tuple(horizons)
        self.names = tuple(names)
        self.lag = min(horizons) if policy == "FirstLag" else 0
        self.pending = deque()
        self.recent = {h: deque() for h in horizons}
        self.total = {h: np.zeros((len(names), 4), dtype=np.float64) for h in horizons}
        self.near = {h: np.zeros_like(self.total[h]) for h in horizons}
        self.i = -1
        self.choice = self.names[1]

    def step(self, completed):
        t = self.i + 1
        if set(completed) != {h for h in self.horizons if t >= h}:
            raise ValueError("Missing or premature horizon")
        bundle = {}
        for h, (issue, loss) in completed.items():
            x = np.array(loss, dtype=np.float64, copy=True)
            if (
                issue + h != t
                or x.shape != self.total[h].shape
                or not np.isfinite(x).all()
                or (x < 0).any()
            ):
                raise ValueError("Invalid completion timestamp or loss matrix")
            bundle[h] = x
        self.pending.append(bundle)
        self.i = t
        if len(self.pending) > self.lag:
            for h, x in self.pending.popleft().items():
                buf = self.recent[h]
                if len(buf) == max(672, 2 * h):
                    self.near[h] -= buf.popleft()
                buf.append(x)
                self.total[h] += x
                self.near[h] += x
        if t % 12 == 0:
            score = np.zeros_like(self.total[self.horizons[0]])
            mass = 0.0
            for h in self.horizons:
                n = t - self.lag - h + 1
                if n < 1:
                    continue
                conf = n / (n + 0.5 * h)
                mass += conf
                for stats in (self.total[h], self.near[h]):
                    scale = stats[0].copy()
                    scale[:2] = np.minimum(scale[:2], stats[self.names.index("M"), :2])
                    score += 0.5 * conf * stats / np.maximum(scale, 1.0e-9)
            level, wave, mae, mse = (score / max(mass, 1.0e-9)).T
            cost = 0.60 * mae + 0.40 * mse
            cost[1] -= 0.0008
            if self.lag:
                risk = np.maximum(0.0, np.maximum(level, wave) - 1)
                cost[risk > risk.min() + 1.0e-12] = np.inf
            else:
                cost += 0.35 * (np.maximum(0.0, level - 1) + np.maximum(0.0, wave - 1))
            self.choice = self.names[int(cost.argmin())]
        return self.choice
