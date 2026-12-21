"""Split transactions by time: oldest 60% train, next 20% validation, newest 20% test."""

from pathlib import Path

import pandas as pd


def time_split(df, train_frac=0.6, val_frac=0.2):
    """Return (train, val, test) in time order, with no timestamp shared between them."""
    df = df.sort_values("Time", kind="stable")

    # Cut on timestamps, not row numbers, so transactions from the same
    # second never end up on both sides of a boundary.
    val_start = df["Time"].iloc[int(len(df) * train_frac)]
    test_start = df["Time"].iloc[int(len(df) * (train_frac + val_frac))]

    train = df[df["Time"] < val_start]
    val = df[(df["Time"] >= val_start) & (df["Time"] < test_start)]
    test = df[df["Time"] >= test_start]
    return train, val, test


def main():
    df = pd.read_csv("creditcard.csv")
    out = Path("data")
    out.mkdir(exist_ok=True)

    for name, part in zip(["train", "val", "test"], time_split(df)):
        part.to_csv(out / f"{name}.csv", index=False)
        print(
            f"{name:5}  rows={len(part):,}  frauds={part['Class'].sum()}  "
            f"fraud_rate={part['Class'].mean():.3%}  "
            f"hours={part['Time'].min() / 3600:.1f}-{part['Time'].max() / 3600:.1f}"
        )


if __name__ == "__main__":
    main()
