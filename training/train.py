"""Milestone 1: train a baseline logistic regression and report its scores."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

THRESHOLD = 0.5  # the default for the baseline; tuned on validation in milestone 2


def load(name):
    """Return (inputs, answers) for one split."""
    df = pd.read_csv(f"data/{name}.csv")
    # Time is only used for splitting, and Class is the answer, so neither is an input.
    return df.drop(columns=["Time", "Class"]), df["Class"]


def evaluate(model, name):
    X, y = load(name)
    scores = model.predict_proba(X)[:, 1]  # column 1 is the fraud score
    flagged = scores >= THRESHOLD

    print(
        f"{name:5}  precision={precision_score(y, flagged):.3f}  "
        f"recall={recall_score(y, flagged):.3f}  "
        f"PR-AUC={average_precision_score(y, scores):.3f}  "
        f"flagged={flagged.sum()}  frauds={y.sum()}"
    )


def main():
    X_train, y_train = load("train")

    # The pipeline learns the scaling from the training data only.
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)

    evaluate(model, "val")
    evaluate(model, "test")


if __name__ == "__main__":
    main()
