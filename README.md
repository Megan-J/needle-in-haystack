# needle-in-haystack

Credit card fraud detection, from model training to a scoring API. The goal is a real-time system: transactions streamed through Kafka to a Python scoring service on Kubernetes.

**Result so far:** on 56,962 unseen transactions, the model caught 53 of 75 frauds with 3 false alarms.

**Built with:** Python, XGBoost, scikit-learn, MLflow, FastAPI, Docker, GitHub Actions

## Progress

- [x] Baseline model (logistic regression)
- [x] Better model (random forest and XGBoost, tracked in MLflow)
- [x] Scoring API (FastAPI, with tests, Docker and CI)
- [ ] Kafka streaming (Spring Boot producer, Python consumer)
- [ ] Local Kubernetes deployment
- [ ] Monitoring

## Run the API

The trained model is included, so you don't need the dataset.

```bash
docker compose up --build
```

Then open http://127.0.0.1:8000/docs to try it in the browser.

| Endpoint      | What it does                                                  |
| ------------- | ------------------------------------------------------------- |
| `GET /health` | Checks that the service is up                                 |
| `POST /score` | Takes `V1`-`V28` and `Amount`, returns `score` and `is_fraud` |

## Results

Only about 0.17% of transactions are fraud, so a model that flags nothing would be over 99.8% accurate. I use precision, recall and PR-AUC instead.

**Final model on the test set (75 frauds)**

| Model                          | Precision | Recall | PR-AUC | Caught | False alarms |
| ------------------------------ | --------- | ------ | ------ | ------ | ------------ |
| Logistic regression (baseline) | 0.736     | 0.520  | 0.696  | 39     | 14           |
| XGBoost (final)                | 0.946     | 0.707  | 0.791  | 53     | 3            |

The baseline uses the default 0.5 threshold. XGBoost uses 0.705, tuned for best F1 on the validation set.

**Model comparison on the validation set (57 frauds, threshold 0.5)**

| Model               | Precision | Recall | PR-AUC |
| ------------------- | --------- | ------ | ------ |
| Logistic regression | 0.659     | 0.474  | 0.651  |
| Random forest       | 0.951     | 0.684  | 0.773  |
| XGBoost             | 0.857     | 0.737  | 0.781  |

## Decisions

- **Split by time, not at random.** The model is always scored on transactions later than those it learned from, as it would be in production.
- **Test set kept for final scores.** The model and threshold were chosen on validation only.
- **No class weighting.** It raised logistic regression's PR-AUC to 0.772, but with far more false alarms at 0.5. It made little difference to the tree models.
- **XGBoost over random forest.** They were nearly tied on validation. Both beat the baseline, likely because trees can learn combinations of columns.

## Limitations

- With only 75 frauds in the test set, small differences between models may be noise.
- `V1`-`V28` are anonymized, so it's hard to explain a prediction in plain terms.

## Train it yourself

Download `creditcard.csv` from the [ULB credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into the repo folder. Then, from that folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements/dev.txt

python training/split.py        # writes data/train.csv, val.csv, test.csv
python training/train.py        # trains the baseline
python training/track.py        # runs the experiments and logs them to MLflow
python training/save_model.py   # saves the final model and threshold to model/

mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse the runs
uvicorn app:app --reload                            # run the API without Docker
pytest                                              # run the tests
```

On a Mac, XGBoost may need `brew install libomp`.

<details>
<summary>Data split and exploration</summary>

| Split      | Share      | Rows    | Frauds |
| ---------- | ---------- | ------- | ------ |
| Train      | oldest 60% | 170,882 | 360    |
| Validation | next 20%   | 56,963  | 57     |
| Test       | newest 20% | 56,962  | 75     |

There are no missing values. The 1,081 duplicate rows are kept.

Fraud patterns, from the training set only (`python training/explore.py`):

- The median fraud amount is lower than the legitimate one (11.39 vs 21.90), but the mean is higher (111.58 vs 87.29).
- `V17`, `V14` and `V12` averages are far lower for fraud (6 to 9 standard deviations). `V11` is higher.
- These compare averages, so individual frauds can still look ordinary.

</details>

## Layout

| Path        | Contents                                         |
| ----------- | ------------------------------------------------ |
| `app.py`    | Scoring API                                      |
| `training/` | Split, exploration, experiments and model saving |
| `model/`    | Saved model and threshold, used by the API       |
| `tests/`    | API tests                                        |
| `data/`     | Generated splits (not committed)                 |
