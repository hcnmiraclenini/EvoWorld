"""Model path and time-boundary checks. Synthetic inputs are for API testing only."""

import unittest
from pathlib import Path
import numpy as np
import torch
from evoworld_lean.engine import EvoWorldDual
from evoworld_lean.engine.stream import WEIGHTS


@unittest.skipUnless((WEIGHTS / "EvoWorld.pt").is_file(), "weights missing")
class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model = EvoWorldDual("ETTh1")
        ex = cls.model.experts
        t = cls.model.first
        x = torch.randn(t + 3, 7, generator=torch.Generator().manual_seed(12)) * 0.15
        sine = torch.sin(torch.arange(t + 3) * 2 * np.pi / (365.25 * 24))
        x[:, ex.p["annual"]["ids"]] += sine[:, None]
        cls.raw = (x * ex.p["std"] + ex.p["mu"]).numpy()

    def test_start_update(self):
        m = self.model
        i = m.first
        h = self.raw[:i].copy()
        a = m.start(h)
        self.assertEqual(m.choice, m.names[1])
        self.assertEqual(a.shape, (720, 7))
        self.assertTrue(np.isfinite(a).all())
        h[:] += 5
        b = m.update(self.raw[i])
        self.assertEqual(m.origin, i + 1)
        np.testing.assert_allclose(m.start(self.raw[:i]), a, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(m.update(self.raw[i]), b, rtol=1e-5, atol=1e-5)
        with self.assertRaises(ValueError):
            m.update(np.full(7, np.nan))

    def test_future_changes_cannot_change_prediction(self):
        m = self.model
        t = m.first
        ex = m.experts
        with torch.inference_mode():
            x = torch.tensor(self.raw)
            saved = [v[None] for v in ex.states(x, t)]

            def predict(data):
                z = (data - ex.p["mu"]) / ex.p["std"]
                i = torch.tensor([t])
                a = ex.primary(data, z, i, saved)
                return (a, *ex.other(z, i, a))

            last = predict(x[:t])
            x[t:] += 1000
            other = predict(x)
            for a, b in zip(last, other):
                torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
