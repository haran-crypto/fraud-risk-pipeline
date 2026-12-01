"""Step 2: train the ML scorer and save it with a held-out test set."""
import argparse
import os
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split


def main(data: str, model_out: str, seed: int):
    df = pd.read_csv(data)
    features = [c for c in df.columns if c != "is_fraud"]
    X, y = df[features], df["is_fraud"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed)

    model = HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.1, max_iter=200, random_state=seed)
    model.fit(X_tr, y_tr)

    ds_file = os.path.join(os.path.dirname(data), "dataset.txt")
    dataset = open(ds_file).read().strip() if os.path.exists(ds_file) else "synthetic"

    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    joblib.dump({"model": model, "features": features, "dataset": dataset,
                 "X_test": X_te, "y_test": y_te}, model_out)
    print(f"Trained on {len(X_tr):,} rows ({dataset}) -> {model_out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/transactions.csv")
    ap.add_argument("--model-out", default="models/model.joblib")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    main(a.data, a.model_out, a.seed)
