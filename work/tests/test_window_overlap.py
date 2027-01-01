from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from train_refresh_model import CATEGORICAL, NUMERIC
from validation_audit import window_overlap_check


class WindowOverlapTest(unittest.TestCase):
    def test_dropping_window_features_removes_planted_signal(self):
        rng = np.random.default_rng(0)
        groups = np.repeat(np.arange(6), 200)
        y = rng.integers(0, 2, 1200)
        frame = pd.DataFrame({
            **{name: rng.normal(size=1200) for name in NUMERIC},
            **{name: rng.choice(["a", "b"], 1200) for name in CATEGORICAL},
        })
        frame["days_with_impressions"] = y * 30 + rng.normal(0, 1, 1200)
        folds = list(GroupKFold(3).split(frame, y, groups))

        result = window_overlap_check(frame, y, folds)

        self.assertEqual(len(result["dropped_features"]), 13)
        self.assertIn("days_with_impressions", result["dropped_features"])
        self.assertNotIn("content_age_days", result["dropped_features"])
        self.assertGreaterEqual(result["all_features"]["roc_auc"], 0.95)
        self.assertLessEqual(result["outside_label_window_only"]["roc_auc"], 0.60)
        self.assertIsNone(result["all_features"]["p@1000"])
        self.assertIsNone(result["outside_label_window_only"]["p@1000"])
