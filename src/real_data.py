"""Load the public credit-card fraud dataset (284,807 transactions, 492 frauds) from OpenML.

Features are anonymised (V1..V28 from PCA) plus Time and Amount, so our hand-made signals
(velocity, device, geo) do not exist here. That is realistic: real data rarely matches your design.
"""
import pandas as pd

OPENML_ID = 1597  # "creditcard"


def load() -> pd.DataFrame:
    from sklearn.datasets import fetch_openml
    ds = fetch_openml(data_id=OPENML_ID, as_frame=True, parser="auto")
    df = ds.frame.copy()
    target = ds.target_names[0] if ds.target_names else "Class"
    df = df.rename(columns={target: "is_fraud"})
    df["is_fraud"] = df["is_fraud"].astype(str).str.strip("'\"").astype(int)
    for c in df.columns:
        if c != "is_fraud":
            df[c] = pd.to_numeric(df[c])
    return df
