import unittest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audit.run_agentsnet_audit import cumulative_exposure_gains


class CumulativeExposureSchedulerTest(unittest.TestCase):
    def test_cumulative_exposure_gain_is_uniform_without_weights(self):
        names = ["a", "b", "c", "d", "e"]
        weights = {name: 1.0 for name in names}

        gains = cumulative_exposure_gains(names, weights, selected=[])

        self.assertEqual(gains["a"], 4.0)
        self.assertEqual(gains["b"], 6.0)
        self.assertEqual(gains["c"], 6.0)
        self.assertEqual(gains["d"], 4.0)
        self.assertEqual(gains["e"], 0.0)

    def test_cumulative_exposure_gain_moves_toward_high_weight_node(self):
        names = ["a", "b", "c", "d", "e"]
        weights = {"a": 1.0, "b": 1.0, "c": 1.0, "d": 10.0, "e": 1.0}

        gains = cumulative_exposure_gains(names, weights, selected=[])

        self.assertGreater(gains["d"], gains["c"])


if __name__ == "__main__":
    unittest.main()
