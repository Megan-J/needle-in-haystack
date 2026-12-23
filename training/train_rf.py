"""Milestone 2: train a random forest and score it on the validation set.

The test set is left alone until a final model and threshold have been chosen.
"""

from sklearn.ensemble import RandomForestClassifier

from train import evaluate, load


def main():
    X_train, y_train = load("train")

    # Like XGBoost, trees split on cutoffs, so the inputs don't need scaling.
    model = RandomForestClassifier(
        n_estimators=300,  # number of trees, each built independently
        random_state=42,  # makes runs repeatable
        n_jobs=-1,  # use every CPU core
    )
    model.fit(X_train, y_train)

    evaluate(model, "val")


if __name__ == "__main__":
    main()
