"""EvoWorld Lean. One selection policy, three historical regressions."""

import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from .engine.stream import EvoWorldDual, WEIGHTS
from .config import RUNTIME_POLICY
from .engine.base.features import PER
from .history import bank, decompose, fit_year
from .feedback import Feedback, blend, SOURCES, COMPONENTS

DATASETS = json.loads(Path(__file__).with_name("datasets.json").read_bytes())
TASKS = tuple(DATASETS)


class EvoWorldLean:
    """One aligned sequence per instance, in original units, zero-based origins."""

    sources = SOURCES
    components = COMPONENTS

    def __init__(self, task, weights=WEIGHTS):
        if task not in TASKS:
            raise ValueError(f"Unknown task {task!r}. Choose from {TASKS}")
        self.task = task
        self.weights_dir = Path(weights).resolve()
        self._engine = EvoWorldDual(task, weights=self.weights_dir, policy=RUNTIME_POLICY)
        self.horizons = self._engine.horizons
        self.spans = tuple(zip((0,) + self.horizons, self.horizons))
        self.channels = self._engine.c
        self.first = self._engine.first
        self.day = PER[task]
        self._a = DATASETS[task]["end_train"]
        self._started = False
        with np.load(self.weights_dir / f"{task}.fit.npz", allow_pickle=False) as data:
            self._G = data["shared"]
            self._P = data["personal"]
            self._sha = str(data["train_sha"])
        file = self.weights_dir / f"{task}.K.npz"
        if file.is_file():
            with np.load(file, allow_pickle=False) as z:
                self._K = list(zip(z["L"], z["R"]))
        else:
            self._K = np.load(self.weights_dir / f"{task}.K.npy", mmap_mode="r", allow_pickle=False)

    def _scale(self, x):
        p = self._engine.experts.p
        return ((x - p["mu"]) / p["std"]).T.contiguous().numpy()

    @torch.inference_mode()
    def start(self, history):
        """Cold start. Row zero and channel order must match the original task."""
        if len(history) < self.first:
            raise ValueError(f"Need at least {self.first} aligned observations")
        raw = torch.as_tensor(np.array(history[: self._a], copy=True, dtype="f"))
        if (
            tuple(raw.shape) != (self._a, self.channels)
            or hashlib.sha256(self._scale(raw).tobytes()).hexdigest() != self._sha
        ):
            raise ValueError(
                "Training prefix mismatch. Check raw units, first timestamp and columns."
            )
        self._started = False
        self._years = [fit_year(y, self.day) for y in self._scale(raw)]
        self._engine.start(history)
        self._trust = Feedback(self.spans, self.channels)
        return self._issue()

    @torch.inference_mode()
    def update(self, row):
        """Observe exactly one completed real row and forecast the next horizon."""
        if not self._started:
            raise RuntimeError("Call start(history) before update(row)")
        self._engine.update(row)
        self._started = False
        return self._issue()

    def _references(self, y, c, t):
        H = self.horizons[-1]
        u, yr = decompose(y, self.day, H, self._years[c])
        return np.stack(bank(u, yr, t, self.day, self.spans, self._G, self._P[c], self._K[c]))

    def _issue(self):
        m = self._engine
        self.origin = m.origin
        self.choices = (m.choice,)
        pred = m.journal[-1][0]
        x = self._scale(m.raw)
        anchor = pred[m.choice].float().numpy()
        t = np.array([self.origin])
        extra = [self._references(y, c, t)[:, 0] for c, y in enumerate(x)]
        frame = np.concatenate([anchor[None], np.stack(extra, axis=1)], 0)
        if m.selector.i % 12 == 0:
            self._weights = self._trust.step(frame, x[:, -12:])
        self._forecast = blend(frame, self._weights, self.spans)
        if not np.isfinite(self._forecast).all():
            raise ArithmeticError("Nonfinite prediction")
        self._started = True
        p = m.experts.p
        return self._forecast * p["std"].numpy() + p["mu"].numpy()

    @property
    def standardized(self):
        if not self._started:
            raise RuntimeError("No active forecast")
        return self._forecast.copy()

    @property
    def weights(self):
        """Copy of [channel, lead segment, level/shape, source] coefficients."""
        if not self._started:
            raise RuntimeError("No active forecast")
        return self._weights.copy()
