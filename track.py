"""Milestone 2: record experiments in MLflow, then score the chosen model on test.

Models and thresholds are compared on validation. Only the final choice touches test.
"""

import os

import mlflow
from sklearn.metrics import average_precision_score, precision_score, recall_score

from compare_weights import forest, logistic, xgboost
from train import load
from tune_threshold import best_f1


def metrics(y, scores, threshold, prefix):
    flagged = scores >= threshold
    return {
        f"{prefix}_precision": precision_score(y, flagged),
        f"{prefix}_recall": recall_score(y, flagged),
        f"{prefix}_pr_auc": average_precision_score(y, scores),
        f"{prefix}_flagged": int(flagged.sum()),
    }


def main():
    X_train, y_train = load("train")
    X_val, y_val = load("val")

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("fraud-detection")

    ratio = float((y_train == 0).sum() / (y_train == 1).sum())
    experiments = [
        ("logistic", "none", logistic(None)),
        ("logistic", "balanced", logistic("balanced")),
        ("forest", "none", forest(None)),
        ("forest", "balanced", forest("balanced")),
        *[("xgboost", round(w), xgboost(w)) for w in (1, 10, 50, ratio)],
    ]

    for name, weight, model in experiments:
        with mlflow.start_run(run_name=f"{name}-weight-{weight}"):
            model.fit(X_train, y_train)
            scores = model.predict_proba(X_val)[:, 1]
            threshold = float(best_f1(y_val, scores)[0])

            mlflow.log_params({"model": name, "class_weight": weight})
            mlflow.log_metrics(metrics(y_val, scores, 0.5, "val"))
            mlflow.log_param("best_f1_threshold", round(threshold, 4))
            mlflow.log_metrics(metrics(y_val, scores, threshold, "val_tuned"))

    # Final choice, made on validation: unweighted XGBoost at its best-F1 threshold.
    with mlflow.start_run(run_name="final-xgboost"):
        model = xgboost(1)
        model.fit(X_train, y_train)
        threshold = float(best_f1(y_val, model.predict_proba(X_val)[:, 1])[0])

        X_test, y_test = load("test")
        result = metrics(y_test, model.predict_proba(X_test)[:, 1], threshold, "test")

        mlflow.log_params({"model": "xgboost", "class_weight": 1, "threshold": threshold})
        mlflow.log_metrics(result)

    print(f"\nfinal XGBoost on test, threshold={threshold:.3f}, frauds={int(y_test.sum())}")
    for key, value in result.items():
        print(f"  {key} = {value:.3f}")


if __name__ == "__main__":
    main()
