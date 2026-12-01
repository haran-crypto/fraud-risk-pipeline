"""Step 1: generate synthetic payment transactions with fraud patterns."""
import argparse
import os
import numpy as np
import pandas as pd


def _hour_probs():
    p = np.array([1, 1, 1, 1, 1, 2, 3, 5, 6, 7, 7, 7, 7, 7, 7, 7, 7, 8, 9, 9, 8, 6, 3, 2], float)
    return p / p.sum()


def _fraud_hour_probs():
    p = np.array([4, 4, 4, 4, 3, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4], float)
    return p / p.sum()


def generate(n: int = 50_000, fraud_rate: float = 0.02, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    is_fraud = rng.random(n) < fraud_rate

    # Legit traffic: small amounts, familiar devices, daytime, low velocity
    amount = rng.lognormal(mean=6.5, sigma=0.9, size=n)
    txn_last_1h = rng.poisson(0.4, n)
    txn_last_24h = txn_last_1h + rng.poisson(1.2, n)
    new_device = (rng.random(n) < 0.05).astype(int)
    hour = rng.choice(np.arange(24), size=n, p=_hour_probs())
    geo_mismatch = (rng.random(n) < 0.03).astype(int)
    account_age_days = rng.exponential(400, n).astype(int)
    failed_attempts_1h = rng.poisson(0.1, n)

    # Fraud traffic: shift the distributions
    f = is_fraud
    k = int(f.sum())
    amount[f] = rng.lognormal(mean=6.9, sigma=1.1, size=k)
    txn_last_1h[f] = rng.poisson(1.6, k)
    txn_last_24h[f] = txn_last_1h[f] + rng.poisson(1.8, k)
    new_device[f] = (rng.random(k) < 0.30).astype(int)
    hour[f] = rng.choice(np.arange(24), size=k, p=_fraud_hour_probs())
    geo_mismatch[f] = (rng.random(k) < 0.15).astype(int)
    account_age_days[f] = rng.exponential(150, k).astype(int)
    failed_attempts_1h[f] = rng.poisson(0.6, k)

    return pd.DataFrame({
        "amount": amount.round(2),
        "txn_last_1h": txn_last_1h,
        "txn_last_24h": txn_last_24h,
        "new_device": new_device,
        "hour": hour,
        "geo_mismatch": geo_mismatch,
        "account_age_days": account_age_days,
        "failed_attempts_1h": failed_attempts_1h,
        "is_fraud": is_fraud.astype(int),
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "real"], default="synthetic")
    ap.add_argument("--rows", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/transactions.csv")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    if a.source == "real":
        from src.real_data import load
        df = load()
    else:
        df = generate(a.rows, seed=a.seed)
    df.to_csv(a.out, index=False)
    with open(os.path.join(os.path.dirname(a.out), "dataset.txt"), "w") as f:
        f.write(a.source)
    print(f"[{a.source}] wrote {len(df):,} rows, fraud rate {df.is_fraud.mean():.3%} -> {a.out}")
