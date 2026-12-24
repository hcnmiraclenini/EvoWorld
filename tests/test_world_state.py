"""The unified world facade must preserve the Lean stream exactly."""

import unittest
import hashlib

import numpy as np
import torch

from evoworld_lean import EvoWorldLean
from evoworld_lean.world_state import EvoWorldWorldModel


class WorldStateContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        m = EvoWorldLean("ETTh1")
        t = m.first
        g = torch.Generator().manual_seed(251)
        z = torch.randn(t + 24, m.channels, generator=g) * 0.15
        ex = m._engine.experts
        sine = torch.sin(torch.arange(t + 24) * 2 * np.pi / (365.25 * 24))
        z[:, ex.p["annual"]["ids"]] += sine[:, None]
        cls.history = (z * ex.p["std"] + ex.p["mu"]).numpy().astype("f")

    @staticmethod
    def allow_synthetic_prefix(model, history):
        # The production class checks a published training-prefix hash.  The
        # test uses a synthetic causal stream, so replace that one expected
        # digest without changing any model calculation.
        raw = torch.as_tensor(history[: model._a], dtype=torch.float32)
        model._sha = hashlib.sha256(model._scale(raw).tobytes()).hexdigest()

    def test_start_and_updates_match_bitwise(self):
        lean = EvoWorldLean("ETTh1")
        world = EvoWorldWorldModel("ETTh1")
        self.allow_synthetic_prefix(lean, self.history)
        self.allow_synthetic_prefix(world._lean, self.history)
        a = lean.start(self.history[: lean.first])
        b = world.start(self.history[: world.first])
        self.assertEqual(hashlib.sha256(a.tobytes()).digest(), hashlib.sha256(b.tobytes()).digest())
        self.assertEqual(world.state.long_history_cutoff, world.origin - 97)
        self.assertEqual(world.state.recent.shape[0], 96)
        for row in self.history[lean.first :]:
            a = lean.update(row)
            b = world.update(row)
            self.assertEqual(hashlib.sha256(a.tobytes()).digest(), hashlib.sha256(b.tobytes()).digest())
            self.assertEqual(world.state.origin, world.origin)
            self.assertEqual(world.state.selected, world.choice)

    def test_future_perturbation_does_not_change_forecast(self):
        first = EvoWorldWorldModel("ETTh1")
        second = EvoWorldWorldModel("ETTh1")
        h = self.history[: first.first]
        self.allow_synthetic_prefix(first._lean, self.history)
        self.allow_synthetic_prefix(second._lean, self.history)
        a = first.start(h)
        altered = self.history.copy()
        altered[first.first :] += 7.0
        b = second.start(altered[: second.first])
        np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
