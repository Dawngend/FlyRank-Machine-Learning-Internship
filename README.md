# Content Decay Ranking

[![smoke-test](https://github.com/Dawngend/FlyRank-Machine-Learning-Internship/actions/workflows/smoke-test.yml/badge.svg)](https://github.com/Dawngend/FlyRank-Machine-Learning-Internship/actions/workflows/smoke-test.yml)

A content team has 30,000 pages and only enough time to review about a thousand. Which pages should they open first?

This is my capstone for the FlyRank machine learning internship. I ranked 30,000 pages from 32 clients by how likely they are to be losing search traffic, and compared a simple hand rule, logistic regression and a random forest.

| Method | Precision in the top 1,000 | Spread between folds |
| --- | --- | --- |
| Any page at random (base rate) | 0.542 | |
| Hand rule | 0.586 | 0.092 |
| Logistic regression | 0.710 | 0.084 |
| Random forest | 0.726 | 0.054 |

These are averages over five test splits, and the spread is the standard deviation. Both models beat the hand rule. The random forest is only 0.016 ahead of logistic regression, which is smaller than the spread, so I do not claim it is clearly better.

**How I kept the test fair:**

- No client is in both train and test. A plain random split would have made the random forest's precision in the top 50 look 22.7% better than it is.
- Two columns, `impressions_last_30d` and `impressions_prev_30d`, rebuild the label exactly when used together. They are not in the model.
- [Tests](work/tests/test_leakage_and_split.py) check both points, and GitHub reruns the capstone scripts on every push to `main`.

**Read it:** [paper](https://dawngend.github.io/FlyRank-Machine-Learning-Internship/) · [full report](work/capstone_report.md) · [capstone notebook](work/notebooks/capstone.ipynb)

**Run it** (Python 3.12 or newer, a few minutes after the install):

```bash
git clone https://github.com/Dawngend/FlyRank-Machine-Learning-Internship.git
cd FlyRank-Machine-Learning-Internship
pip install -r requirements.txt pytest
python scripts/01_prepare_features.py
python -m pytest work/tests
python work/scripts/train_refresh_model.py
python work/scripts/validation_audit.py
```

**What is mine:** the scripts, tests, results, report and filled-in notebooks in `work/`. The rest, including the blank templates in `work/`, is the [FlyRank starter kit](docs/STARTER_KIT.md).

**Limits:**

- This finds pages that are already losing traffic. It is not proof that it can forecast a future drop: 13 features come from the same 90 days that the label is measured in, and without them precision in the top 1,000 falls from 0.726 to 0.604. A real forecast needs dated data, with features from before the label period.
- The ranking helps a person choose what to review. It does not prove that refreshing a page brings traffic back.

**Correction, January 2027:** the hand rule was scored without its own tie-break, which made it look weaker (0.558 instead of 0.586). The results here and in the paper are corrected. The week 5 and week 6 notebooks still show the earlier run.
