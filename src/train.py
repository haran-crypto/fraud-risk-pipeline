"""Step 2: train the ML scorer and save it with a held-out test set."""
import argparse
import os
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

FEATURES = ["amount", "txn_last_1h", "txn_last_24h", "new_device",
            "hour", "geo_mismatch", "account_age_days", "failed_attempts_1h"]


def main(data: str, model_out: str, seed: int):
    df = pd.read_csv(data)
    X, y = df[FEATURES], df["is_fraud"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed)

    model = HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.1, max_iter=200, random_state=seed)
    model.fit(X_tr, y_tr)

    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "X_test": X_te, "y_test": y_te}, model_out)
    print(f"Trained on {len(X_tr):,} rows -> {model_out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/transactions.csv")
    ap.add_argument("--model-out", default="models/model.joblib")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    main(a.data, a.model_out, a.seed)
