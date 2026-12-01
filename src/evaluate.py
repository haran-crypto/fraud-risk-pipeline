"""Step 3: evaluate the model + decision layer and write a report."""
import argparse
import json
import os
import joblib
from sklearn.metrics import roc_auc_score, average_precision_score
from src.decide import decide, STEP_UP_THRESHOLD, BLOCK_THRESHOLD


def main(model_path: str, out_dir: str):
    bundle = joblib.load(model_path)
    model, X, y = bundle["model"], bundle["X_test"], bundle["y_test"].to_numpy()
    scores = model.predict_proba(X)[:, 1]
    decisions = decide(X, scores)

    fraud, legit = y == 1, y == 0
    metrics = {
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
        "thresholds": {"step_up": STEP_UP_THRESHOLD, "block": BLOCK_THRESHOLD},
    }

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    report = f"""# Fraud risk pipeline report

| Metric | Value |
|---|---|
| ROC-AUC | {metrics['roc_auc']} |
| PR-AUC | {metrics['pr_auc']} |
| Test rows | {metrics['test_rows']:,} ({metrics['fraud_rows']:,} fraud) |

## Decision outcomes

| | Allow | Step-up | Block |
|---|---|---|---|
| Fraud transactions | {metrics['fraud_missed_pct']}% (missed) | {metrics['fraud_stepped_up_pct']}% | {metrics['fraud_blocked_pct']}% |
| Legit transactions | {metrics['legit_allowed_pct']}% | {metrics['legit_stepped_up_pct']}% | {metrics['false_decline_pct']}% (false decline) |

Thresholds: step-up at {STEP_UP_THRESHOLD}, block at {BLOCK_THRESHOLD}.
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
