"""Compare model settings on the real credit-card fraud data. Run locally, not in CI.

Usage:  python experiment_real.py            (downloads the dataset from OpenML, caches to data/real.csv)
"""
import os
import sys
import time
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split

CACHE = "data/real.csv"
if os.path.exists(CACHE):
    df = pd.read_csv(CACHE)
else:
    from src.real_data import load
    df = load()
    os.makedirs("data", exist_ok=True)
    df.to_csv(CACHE, index=False)

features = [c for c in df.columns if c != "is_fraud"]
X, y = df[features], df["is_fraud"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
print(f"train {len(X_tr):,} rows, test {len(X_te):,} rows, test frauds {int(y_te.sum())}\n")

variants = {
    "A current (early stopping auto)": dict(max_depth=4, learning_rate=0.1, max_iter=200),
    "B early stopping off": dict(max_depth=4, learning_rate=0.1, max_iter=200, early_stopping=False),
    "C early stopping off + class weights": dict(max_depth=4, learning_rate=0.1, max_iter=200,
                                                 early_stopping=False, class_weight="balanced"),
    "D deeper, slower, more trees": dict(max_depth=6, learning_rate=0.05, max_iter=400, early_stopping=False),
}

print(f"{'variant':42s} {'ROC-AUC':>8s} {'PR-AUC':>8s} {'trees':>6s} {'secs':>6s}")
for name, params in variants.items():
    t = time.time()
    m = HistGradientBoostingClassifier(random_state=42, **params).fit(X_tr, y_tr)
    p = m.predict_proba(X_te)[:, 1]
    print(f"{name:42s} {roc_auc_score(y_te, p):8.4f} {average_precision_score(y_te, p):8.4f} "
          f"{m.n_iter_:6d} {time.time() - t:6.1f}")
    sys.stdout.flush()
