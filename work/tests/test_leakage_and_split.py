from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from train_refresh_model import CATEGORICAL, FEATURE_PATH, NUMERIC, make_folds
from validation_audit import label_reconstruction

LEAKY_COLUMNS = [
    "is_declining_label", "trend_direction", "trend_pct",
    "impressions_last_30d", "impressions_prev_30d",
]


@pytest.fixture(scope="module")
def frame():
    if not FEATURE_PATH.exists():
        pytest.fail("Run python scripts/01_prepare_features.py first")
    return pd.read_csv(FEATURE_PATH)


@pytest.mark.parametrize("column", LEAKY_COLUMNS + ["client_id", "content_id"])
def test_column_is_in_the_data_but_not_in_the_model(frame, column):
    assert column in frame.columns
    assert column not in NUMERIC + CATEGORICAL


def test_two_impression_columns_rebuild_the_label(frame):
    """This is why both columns must stay out of the model."""
    result = label_reconstruction(frame)
    assert result["rows_reconstructed_exactly"] == len(frame)


def test_no_single_model_column_gives_the_label_away(frame):
    label = frame["is_declining_label"]
    for column in NUMERIC:
        correlation = abs(frame[column].corr(label, method="spearman"))
        assert correlation < 0.5, column


def test_no_client_is_in_both_train_and_test(frame):
    clients = frame["client_id"].to_numpy()
    folds = make_folds(frame, frame["is_declining_label"].to_numpy(), clients)
    for train_rows, test_rows in folds:
        assert not set(clients[train_rows]) & set(clients[test_rows])


def test_every_page_is_tested_once(frame):
    folds = make_folds(frame, frame["is_declining_label"].to_numpy(), frame["client_id"].to_numpy())
    tested = np.concatenate([test_rows for _, test_rows in folds])
    assert sorted(tested) == list(range(len(frame)))
