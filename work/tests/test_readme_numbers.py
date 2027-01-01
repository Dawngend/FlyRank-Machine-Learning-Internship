import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def load(name):
    return json.loads((ROOT / "work" / "outputs" / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("model, label", [
    ("baseline_rule", "Hand rule"),
    ("logistic_regression", "Logistic regression"),
    ("random_forest", "Random forest"),
])
def test_table_matches_the_results(model, label):
    result = load("model_comparison.json")["metrics"][model]["p@1000"]
    assert f"| {label} | {result['mean']:.3f} | {result['std']:.3f} |" in README


def test_row_split_inflation_matches_the_audit():
    inflation = load("validation_audit.json")["split_comparison"]["inflation"]
    percent = inflation["random_forest"]["p@50"]["relative_inflation_pct"]
    assert f"{percent:.1f}%" in README
