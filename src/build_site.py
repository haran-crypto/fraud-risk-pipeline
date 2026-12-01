"""Build a single-file interactive demo page (for GitHub Pages) from the trained model."""
import argparse
import datetime
import json
import os
import joblib
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from src import costs
from src.decide import apply_rules, STEP_UP_THRESHOLD, BLOCK_THRESHOLD

MAX_LEGIT = 20_000


def build(model_path="models/model.joblib", out_dir="site_build", template="site/template.html"):
    b = joblib.load(model_path)
    X, y = b["X_test"], b["y_test"].to_numpy()
    scores = b["model"].predict_proba(X)[:, 1]
    rules = apply_rules(X)

    pairs = [[round(float(s), 4), int(r)] for s, r in zip(scores, rules)]
    fraud = [p for p, t in zip(pairs, y) if t == 1]
    legit = [p for p, t in zip(pairs, y) if t == 0]
    legit_n = len(legit)
    if legit_n > MAX_LEGIT:
        idx = np.random.default_rng(0).choice(legit_n, MAX_LEGIT, replace=False)
        legit = [legit[i] for i in sorted(idx)]
    data = {
        "fraud": fraud, "legit": legit,
        "params": {
            "dataset": b.get("dataset", "synthetic"),
            "fraud_n": len(fraud), "legit_n": legit_n,
            "legit_weight": legit_n / len(legit),
            "fraud_loss": costs.FRAUD_LOSS_INR, "lost_sale": costs.LOST_SALE_INR,
            "friction": costs.STEP_UP_FRICTION_INR,
            "step_up": STEP_UP_THRESHOLD, "block": BLOCK_THRESHOLD,
            "roc_auc": round(float(roc_auc_score(y, scores)), 4),
            "pr_auc": round(float(average_precision_score(y, scores)), 4),
            "built": datetime.date.today().isoformat(),
            "commit": os.environ.get("GITHUB_SHA", "local")[:7],
        },
    }
    html = open(template).read().replace("__DATA__", json.dumps(data, separators=(",", ":")))
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "index.html")
    open(path, "w").write(html)
    print(f"Built {path} ({len(html)/1024:.0f} KB)")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/model.joblib")
    ap.add_argument("--out", default="site_build")
    a = ap.parse_args()
    build(a.model, a.out)
