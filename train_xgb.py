"""Milestone 2: train XGBoost and score it on the validation set.

The test set is left alone until a final model and threshold have been chosen.
"""

from xgboost import XGBClassifier

from train import evaluate, load


def main():
    X_train, y_train = load("train")

    # Trees split on cutoffs, so the inputs don't need scaling.
    model = XGBClassifier(
        n_estimators=300,  # number of trees
        max_depth=4,  # questions per path through a tree; small limits overfitting
        learning_rate=0.05,  # how much each new tree is allowed to correct
        random_state=42,  # makes runs repeatable
    )
    model.fit(X_train, y_train)

    evaluate(model, "val")


if __name__ == "__main__":
    main()
