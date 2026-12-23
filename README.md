# needle-in-haystack

Real-time credit card fraud detection: transactions stream through Kafka to a Python scoring service on Kubernetes.

**Status:** milestones 1 and 2 of 6 complete (baseline and better model).

## Run it

Download `creditcard.csv` from the [ULB credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into the repo folder, then:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements/training.txt
python training/split.py   # writes data/train.csv, val.csv, test.csv
python training/train.py   # trains the baseline and prints its scores
python training/track.py   # runs the experiments, logs them to MLflow, scores the final model
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse the runs
```

Other experiment scripts: `training/train_xgb.py`, `training/train_rf.py`, `training/compare_weights.py` and `training/tune_threshold.py`. On a Mac, XGBoost may need `brew install libomp`.

Run all commands from the repo folder.

## Scoring API

```bash
python training/save_model.py   # saves the final model and threshold to model/
uvicorn app:app --reload        # then open http://127.0.0.1:8000/docs
```

Run the tests with `pip install -r requirements/dev.txt`, then `pytest`.

`GET /health` checks the service. `POST /score` takes `V1`-`V28` and `Amount`, and returns `score` and `is_fraud`.

### With Docker

```bash
docker compose up --build   # then open http://127.0.0.1:8000/docs
```

## Layout

| Path | Contents |
| --- | --- |
| `app.py` | Scoring API |
| `training/` | Split, exploration, experiments and model saving |
| `model/` | Saved model and threshold, used by the API |
| `data/` | Generated splits (not committed) |

## Data split

Split by time, so the model is always scored on transactions later than those it learned from.

| Split | Share | Rows | Frauds |
| --- | --- | --- | --- |
| Train | oldest 60% | 170,882 | 360 |
| Validation | next 20% | 56,963 | 57 |
| Test | newest 20% | 56,962 | 75 |

## Data exploration

Run `python training/explore.py` after `training/split.py`. No missing values; 1,081 duplicate rows, which are kept.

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

## Model comparison (validation)

Threshold 0.5, no class weighting.

| Model | Precision | Recall | PR-AUC |
| --- | --- | --- | --- |
| Logistic regression | 0.659 | 0.474 | 0.651 |
| Random forest | 0.951 | 0.684 | 0.773 |
| XGBoost | 0.857 | 0.737 | 0.781 |

- **Class weighting:** raised logistic regression's PR-AUC to 0.772, but with far more false alarms at 0.5. It did not improve PR-AUC for either tree model.
- **Threshold:** tuned for best F1. XGBoost (0.705) and random forest (0.417) both caught 42 of 57 frauds with 2 false alarms.

## Final model

XGBoost, no class weighting, threshold 0.705, all chosen on validation. Random forest was nearly tied.

| Test (75 frauds) | Precision | Recall | PR-AUC | Flagged | Caught | False alarms |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 0.736 | 0.520 | 0.696 | 53 | 39 | 14 |
| XGBoost | 0.946 | 0.707 | 0.791 | 56 | 53 | 3 |

XGBoost likely does better because trees can learn combinations of columns, while logistic regression gives each column one fixed weight. With only 75 test frauds, small differences may be noise.
