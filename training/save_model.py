"""Train the final model and save it, with its threshold, for the scoring API."""

import json
from pathlib import Path

from compare_weights import xgboost
from train import load
from tune_threshold import best_f1

MODEL_DIR = Path("model")


def main():
    X_train, y_train = load("train")
    X_val, y_val = load("val")

    model = xgboost(1)
    model.fit(X_train, y_train)
    threshold = float(best_f1(y_val, model.predict_proba(X_val)[:, 1])[0])

    MODEL_DIR.mkdir(exist_ok=True)
    model.save_model(MODEL_DIR / "model.json")
    # The threshold belongs to this exact model, so they are saved together.
    metadata = {"threshold": threshold, "features": list(X_train.columns)}
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    print(f"saved model to {MODEL_DIR}/ with threshold={threshold:.3f}")


if __name__ == "__main__":
    main()
