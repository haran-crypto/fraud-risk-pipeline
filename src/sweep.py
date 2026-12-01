"""Evaluate ONE threshold pair. The GitHub matrix runs this in parallel for several pairs."""
import argparse
import json
import os
from src.evaluate import compute_metrics

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--step-up", type=float, required=True)
    ap.add_argument("--block", type=float, required=True)
    ap.add_argument("--model", default="models/model.joblib")
    ap.add_argument("--out", default="reports/sweep")
    a = ap.parse_args()
    m = compute_metrics(a.model, a.step_up, a.block)
    m["tag"] = a.tag
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"{a.tag}.json"), "w") as f:
        json.dump(m, f, indent=2)
    print(a.tag, "cost/10k:", m["cost_per_10k_inr"])
