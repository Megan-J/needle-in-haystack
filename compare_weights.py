"""Milestone 2: compare models with and without class weighting on the validation set."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from train import evaluate, load


def logistic(class_weight):
    return make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, class_weight=class_weight)
    )


def forest(class_weight):
    return RandomForestClassifier(
        n_estimators=300, random_state=42, n_jobs=-1, class_weight=class_weight
    )


def xgboost(fraud_weight):
    return XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        random_state=42,
        scale_pos_weight=fraud_weight,
    )


def main():
    X_train, y_train = load("train")
    # Legitimate rows per fraud row: the weight that balances the two classes.
    ratio = (y_train == 0).sum() / (y_train == 1).sum()

    experiments = {
        "logistic, none": logistic(None),
        "logistic, balanced": logistic("balanced"),
        "forest, none": forest(None),
        "forest, balanced": forest("balanced"),
        "xgboost, 1": xgboost(1),
        "xgboost, 10": xgboost(10),
        "xgboost, 50": xgboost(50),
        f"xgboost, {ratio:.0f}": xgboost(ratio),
    }
    for label, model in experiments.items():
        model.fit(X_train, y_train)
        print(f"\n{label}")
        evaluate(model, "val")


if __name__ == "__main__":
    main()
