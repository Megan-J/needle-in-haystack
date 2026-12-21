"""Explore the data: quality checks on the full file, fraud patterns on training data only."""

import pandas as pd


def check_quality(df):
    print("== Data quality (full dataset) ==")
    print(f"rows={len(df):,}  columns={df.shape[1]}")
    print(f"missing values={df.isna().sum().sum()}")
    print(f"duplicate rows={df.duplicated().sum():,}")
    print(f"frauds={df['Class'].sum()}  fraud rate={df['Class'].mean():.3%}")


def compare_amounts(train):
    print("\n== Amount by class (training set; 0 = legitimate, 1 = fraud) ==")
    print(train.groupby("Class")["Amount"].describe().round(2).T.to_string())


def rank_features(train, top=8):
    """Rank V columns by how far apart the fraud and legitimate averages are."""
    features = [f"V{i}" for i in range(1, 29)]
    means = train.groupby("Class")[features].mean()
    # Divide by each column's spread so that columns can be compared fairly.
    gap = (means.loc[1] - means.loc[0]) / train[features].std()

    table = pd.DataFrame(
        {"legit_mean": means.loc[0], "fraud_mean": means.loc[1], "gap_in_std": gap}
    )
    order = gap.abs().sort_values(ascending=False).index
    print(f"\n== Top {top} V columns separating fraud (training set) ==")
    print(table.loc[order].head(top).round(2).to_string())


def main():
    check_quality(pd.read_csv("creditcard.csv"))

    # Validation and test stay out of anything that could shape modeling choices.
    train = pd.read_csv("data/train.csv")
    compare_amounts(train)
    rank_features(train)


if __name__ == "__main__":
    main()
