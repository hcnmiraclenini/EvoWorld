import unittest
from evoworld_lean.world_model import EvoWorldWorldModel


class WorldFacadeTests(unittest.TestCase):
    def test_state_before_start(self):
        model = EvoWorldWorldModel("ETTh1")
        state = model.snapshot()
        self.assertIsNone(state)

    def test_api_shape(self):
        model = EvoWorldWorldModel("ETTh1")
        self.assertEqual(model.first, model._lean.first)
        self.assertEqual(model.horizons, model._lean.horizons)


if __name__ == "__main__":
    unittest.main()
