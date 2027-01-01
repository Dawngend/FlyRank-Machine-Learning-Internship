import sys
import unittest
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from action_playbook import queue_quality  # noqa: E402


class TestQueueQuality(unittest.TestCase):
    def test_lift_and_expected_use_ranked_pool_rate(self):
        y = np.array([1] * 80 + [0] * 20 + [1] * 520 + [0] * 380)
        q = queue_quality(y)

        self.assertEqual(q["p@100"]["precision"], 0.8)
        self.assertEqual(q["p@100"]["lift_vs_base_rate"], 1.3333)
        self.assertEqual(q["p@100"]["expected_by_chance"], 60.0)
        self.assertEqual(q["p@1000"]["lift_vs_base_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
