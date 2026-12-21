# needle-in-haystack

Real-time credit card fraud detection: transactions stream through Kafka to a Python scoring service on Kubernetes.

**Status:** milestone 1 of 6 (baseline model) complete.

## Run it

Download `creditcard.csv` from the [ULB credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into the repo folder, then:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python split.py   # writes data/train.csv, val.csv, test.csv
python train.py   # trains the baseline and prints its scores
```

## Data split

Split by time, so the model is always scored on transactions later than those it learned from.

| Split | Share | Rows | Frauds |
| --- | --- | --- | --- |
| Train | oldest 60% | 170,882 | 360 |
| Validation | next 20% | 56,963 | 57 |
| Test | newest 20% | 56,962 | 75 |

## Data exploration

Run `python explore.py` after `split.py`. No missing values; 1,081 duplicate rows, which are kept.

Fraud patterns, from the training set only:

- The median fraud amount is lower than the legitimate one (11.39 vs 21.90), but the mean is higher (111.58 vs 87.29).
- `V17`, `V14` and `V12` averages are far lower for fraud (6 to 9 standard deviations). `V11` is higher.
- These compare averages, so individual frauds can still look ordinary.

## Results

Baseline: logistic regression on standardized `V1`-`V28` and `Amount`, no class weighting, threshold 0.5.

| Split | Precision | Recall | PR-AUC | Flagged | Frauds |
| --- | --- | --- | --- | --- | --- |
| Validation | 0.659 | 0.474 | 0.651 | 41 | 57 |
| Test | 0.736 | 0.520 | 0.696 | 53 | 75 |

Every later model is compared with these on the same test set. Thresholds are tuned on validation only.
