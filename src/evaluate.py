"""Step 3: evaluate the model + decision layer and write a report."""
import argparse
import json
import os
import joblib
from sklearn.metrics import roc_auc_score, average_precision_score
from src.costs import cost_per_10k
from src.decide import decide, STEP_UP_THRESHOLD, BLOCK_THRESHOLD


def compute_metrics(model_path, step_up=STEP_UP_THRESHOLD, block=BLOCK_THRESHOLD):
    bundle = joblib.load(model_path)
    model, X, y = bundle["model"], bundle["X_test"], bundle["y_test"].to_numpy()
    scores = model.predict_proba(X)[:, 1]
    decisions = decide(X, scores, step_up, block)

    fraud, legit = y == 1, y == 0
    missed = int((decisions[fraud] == "allow").sum())
    false_declines = int((decisions[legit] == "block").sum())
    step_ups = int((decisions == "step_up").sum())

    return {
        "dataset": bundle.get("dataset", "synthetic"),
        "roc_auc": round(float(roc_auc_score(y, scores)), 4),
        "pr_auc": round(float(average_precision_score(y, scores)), 4),
        "test_rows": int(len(y)),
        "fraud_rows": int(fraud.sum()),
        "fraud_blocked_pct": round(float((decisions[fraud] == "block").mean() * 100), 2),
        "fraud_stepped_up_pct": round(float((decisions[fraud] == "step_up").mean() * 100), 2),
        "fraud_missed_pct": round(float((decisions[fraud] == "allow").mean() * 100), 2),
        "legit_allowed_pct": round(float((decisions[legit] == "allow").mean() * 100), 2),
        "legit_stepped_up_pct": round(float((decisions[legit] == "step_up").mean() * 100), 2),
        "false_decline_pct": round(float((decisions[legit] == "block").mean() * 100), 2),
        "cost_per_10k_inr": cost_per_10k(len(y), missed, false_declines, step_ups),
        "thresholds": {"step_up": step_up, "block": block},
    }


def main(model_path: str, out_dir: str):
    m = compute_metrics(model_path)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(m, f, indent=2)

    report = f"""# Fraud risk pipeline report ({m['dataset']} data)

| Metric | Value |
|---|---|
| ROC-AUC | {m['roc_auc']} |
| PR-AUC | {m['pr_auc']} |
| Test rows | {m['test_rows']:,} ({m['fraud_rows']:,} fraud) |
| Est. cost per 10,000 transactions | INR {m['cost_per_10k_inr']:,} |

## Decision outcomes

| | Allow | Step-up | Block |
|---|---|---|---|
| Fraud transactions | {m['fraud_missed_pct']}% (missed) | {m['fraud_stepped_up_pct']}% | {m['fraud_blocked_pct']}% |
| Legit transactions | {m['legit_allowed_pct']}% | {m['legit_stepped_up_pct']}% | {m['false_decline_pct']}% (false decline) |

Thresholds: step-up at {m['thresholds']['step_up']}, block at {m['thresholds']['block']}.
"""
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/model.joblib")
    ap.add_argument("--out", default="reports")
    a = ap.parse_args()
    main(a.model, a.out)
