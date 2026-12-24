"""Unified world-state facade for the frozen EvoWorld Lean inference graph.

The facade gives the complete Lean pipeline one state-space interface.  It does
not duplicate numerical kernels or alter their order, so its predictions remain
bitwise comparable with :class:`EvoWorldLean`.
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np
import torch

from .model import EvoWorldLean, TASKS, WEIGHTS


@dataclass(frozen=True)
class WorldState:
    """A read-only view of every state that evolves online.

    ``recent`` and ``long_memory`` describe information available to the next
    transition.  ``candidate_bank`` contains the already-generated trajectories
    and ``feedback`` contains only matured evidence.  The values are views of
    the underlying Lean instance and are never used as future observations.
    """

    task: str
    origin: int
    recent_start: int
    long_history_cutoff: int
    recent: Any
    long_memory: Any
    candidate_bank: Mapping[str, Any]
    feedback: Any
    selected: Optional[str]
    choices: tuple
    forecast: Any
    standardized: Any
    # These lifecycle fields are metadata only.  They do not alter any value
    # consumed by the frozen Lean predictor.
    started: bool = False
    choice: Optional[str] = None
    candidate_count: int = 0


class EvoWorldWorldModel:
    """One world-model API over the complete, frozen Lean transition system.

    The state transition is conceptually

    ``S[t+1] = T(S[t], x[t])``

    where ``S`` includes recent state, long-memory references, generated
    candidates, delayed feedback and the selected readout.  The implementation
    deliberately delegates to ``EvoWorldLean`` so the existing 0.246611 / 0.283814
    results remain unchanged.
    """

    def __init__(self, task: str, weights=WEIGHTS):
        if task not in TASKS:
            raise ValueError(f"Unknown task {task!r}. Choose from {TASKS}")
        self._weights = weights
        # The shipped Lean facade resolves its frozen weight directory itself.
        # ``weights`` is retained for provenance and API compatibility.  The
        # frozen Lean implementation resolves its checked-in weights itself,
        # so this facade does not inject a second parameter source.
        self._lean = EvoWorldLean(task)
        self.state: Optional[WorldState] = None

    @property
    def task(self):
        return self._lean.task

    @property
    def first(self):
        return self._lean.first

    @property
    def horizons(self):
        return self._lean.horizons

    @property
    def channels(self):
        return self._lean.channels

    @property
    def origin(self):
        return self._lean.origin

    @property
    def standardized(self):
        return self._lean.standardized

    @property
    def weights(self):
        return self._lean.weights

    @property
    def choice(self):
        choices = getattr(self._lean, "choices", ())
        return choices[0] if choices else None

    @property
    def choices(self):
        return self._lean.choices

    def _snapshot(self, raw_forecast):
        engine = self._lean._engine
        raw = engine.raw
        origin = int(engine.origin)
        # ``history.bank`` uses windows ending at origin - 1.  Thus the oldest
        # observation available to the long branch is origin - 97.
        cutoff = max(0, origin - 97)
        # Keep snapshots detached from the mutable online engine.  This makes
        # the state object safe to inspect or serialize without allowing a
        # diagnostic edit to change a later forecast.
        recent = raw[max(0, origin - 96):origin].detach().clone()
        long_memory = raw[:cutoff].detach().clone()
        bank = engine.journal[-1][0] if engine.journal else {}
        bank = {
            key: value.detach().clone() if torch.is_tensor(value) else np.array(value, copy=True)
            for key, value in bank.items()
        }
        feedback = deepcopy(getattr(self._lean, "_trust", None))
        self.state = WorldState(
            task=self.task,
            origin=origin,
            recent_start=max(0, origin - 96),
            long_history_cutoff=cutoff,
            recent=recent,
            long_memory=long_memory,
            candidate_bank=bank,
            feedback=feedback,
            selected=self.choice,
            choices=self.choices,
            forecast=np.array(raw_forecast, copy=True),
            standardized=np.array(self.standardized, copy=True),
            started=True,
            choice=self.choice,
            candidate_count=len(bank),
        )

    def start(self, history):
        """Initialize from real history and issue the first forecast."""
        out = self._lean.start(history)
        self._snapshot(out)
        return out

    def update(self, observation):
        """Consume one newly observed real row and issue the next forecast."""
        out = self._lean.update(observation)
        self._snapshot(out)
        return out

    def reset(self):
        """Drop the facade state.  The next call must be ``start``."""
        self.state = None
        self._lean = EvoWorldLean(self.task)

    def snapshot(self):
        """Return the last state view, or ``None`` before cold start."""
        return self.state

    @property
    def core(self):
        """Expose the delegated Lean core for diagnostics and compatibility."""
        return self._lean

    def __getattr__(self, name):
        # Preserve access to established diagnostics while keeping the unified
        # facade as the public entry point.
        return getattr(self._lean, name)

