import unittest
from types import SimpleNamespace
import numpy as np
import torch

from evoworld_lean.engine.selector import Selector
from evoworld_lean.engine.corrections import metrics
from evoworld_lean.engine.delayed import observed
from evoworld_lean.engine.stream import ClosedBlocks


class CausalTests(unittest.TestCase):
    def test_exact_boundary(self):
        router = Selector([12], ["A", "M"], "Dual")
        errors = np.array([[1.0, 1.0, 1.0, 1.0], [20.0, 20.0, 20.0, 20.0]])
        for _ in range(12):
            self.assertEqual(router.step({}), "M")
        self.assertEqual(router.step({12: (0, errors)}), "A")
        with self.assertRaises(ValueError):
            router.step({12: (2, errors)})
        with self.assertRaises(ValueError):
            router.step({})

    def test_component_identity(self):
        rng = torch.Generator().manual_seed(987)
        for h in [48, 96, 192, 336, 720]:
            a = metrics(torch.randn(10, 4, h, generator=rng))
            torch.testing.assert_close(a[:, 0] + a[:, 1], a[:, 3])
            torch.testing.assert_close(a[:, 4] + a[:, 5], a[:, 3])

    def test_vectorized_matches_sequential(self):
        torch.set_num_threads(1)
        n, c, h = 781, 2, 48
        g = torch.Generator().manual_seed(174)

        def sample(*shape):
            return torch.randn(*shape, generator=g)

        d = SimpleNamespace(day=24, week=168, c=c)
        t = torch.arange(96, 96 + n)
        x = sample(c, int(t[-1]) + h)
        a = sample(n, c, h)
        z = sample(n, c, h)
        scale = sample(n, c, 1).abs() + 0.1
        q = SimpleNamespace(t=t, x=x, a=a, delta=z, C=c, sc=scale, day=d.day)
        ref = observed(q, 0, h, False)
        blocks = ClosedBlocks(d, [(0, h)])
        journal = []
        for j, i in enumerate(t.tolist()):
            reward, = blocks.update(x[:, :i].T, journal)
            for test, expected in zip([reward[0]], [ref]):
                torch.testing.assert_close(test[0], expected[j], rtol=1e-6, atol=1e-6)
            journal.append(({"A": a[j]}, z[j], scale[j, :, 0]))

    def test_future_perturbation(self):
        g = torch.Generator().manual_seed(2)
        t = torch.arange(96, 300)
        x = torch.randn(3, 400, generator=g)
        a = torch.randn(len(t), 3, 48, generator=g)
        z = torch.randn(a.shape, generator=g)
        q = SimpleNamespace(t=t, x=x, a=a, delta=z, C=3, sc=torch.ones(len(t), 3, 1), day=24)
        before = [observed(q, 0, 48, False)]
        cut = 173
        x[:, cut:] += 1000
        after = [observed(q, 0, 48, False)]
        for one, two in zip(before, after):
            torch.testing.assert_close(one[t <= cut], two[t <= cut], rtol=0, atol=0)
            self.assertTrue((one[t > cut] != two[t > cut]).any())


if __name__ == "__main__":
    unittest.main()
