"""Milestone 2: choose a decision threshold on the validation set (never the test set)."""

import numpy as np
from sklearn.metrics import precision_recall_curve

from compare_weights import forest, xgboost
from train import load


def best_f1(y, scores):
    """Return (threshold, precision, recall, f1) for the threshold with the highest F1."""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    # The curve ends with an extra point that has no threshold, so drop it.
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    i = f1.argmax()
    return thresholds[i], precision[i], recall[i], f1[i]


def main():
    X_train, y_train = load("train")
    X_val, y_val = load("val")

    for name, model in {"xgboost": xgboost(1), "random forest": forest(None)}.items():
        model.fit(X_train, y_train)
        scores = model.predict_proba(X_val)[:, 1]

        print(f"\n== {name} ==")
        print("threshold  precision  recall  caught  false_alarms")
        t, *_ = best_f1(y_val, scores)
        for threshold in [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, t]:
            flagged = scores >= threshold
            caught = int((flagged & (y_val == 1)).sum())
            print(
                f"{threshold:9.3f}  {caught / max(flagged.sum(), 1):9.3f}  "
                f"{caught / y_val.sum():6.3f}  {caught:6}  {int(flagged.sum()) - caught:12}"
            )

        t, p, r, f1 = best_f1(y_val, scores)
        print(f"best F1={f1:.3f} at threshold={t:.3f}")


if __name__ == "__main__":
    main()
