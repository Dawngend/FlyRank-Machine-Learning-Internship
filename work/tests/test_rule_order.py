from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from baseline_action_score import scores_in_row_order
from train_refresh_model import precision_at_k


class RuleOrderTest(unittest.TestCase):
    def test_tie_breaking_uses_impressions_90d(self):
        frame = pd.DataFrame({
            "days_since_last_update": [0, 0, 0, 200],
            "impressions_90d": [10, 300, 50, 600],
            "word_count": [0, 0, 0, 0],
            "avg_position": [0, 0, 0, 0],
            "content_age_days": [0, 0, 0, 0],
            "ctr": [0, 0, 0, 0],
            "sessions_90d": [0, 0, 0, 0],
            "engagement_rate": [0, 0, 0, 0],
            "scroll_rate": [0, 0, 0, 0],
        })

        scores = scores_in_row_order(frame)

        self.assertEqual(list(np.argsort(-scores, kind="stable")), [3, 1, 2, 0])
        self.assertEqual(precision_at_k(np.array([0, 1, 0, 1]), scores, 2), 1.0)


if __name__ == "__main__":
    unittest.main()
