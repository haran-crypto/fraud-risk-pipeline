"""Combine the matrix results into one markdown table (stdlib only)."""
import glob
import json
import os
import sys


def build(rows):
    rows = sorted(rows, key=lambda r: r["cost_per_10k_inr"])
    best = rows[0]["tag"] if rows else None
    out = ["## Threshold sweep", "",
           "| Setting | Step-up | Block | Fraud missed | Fraud blocked | False declines | Good customers challenged | Est. cost / 10k (INR) |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        t = r["thresholds"]
        name = r["tag"] + (" (lowest cost)" if r["tag"] == best else "")
        out.append(f"| {name} | {t['step_up']} | {t['block']} | {r['fraud_missed_pct']}% | "
                   f"{r['fraud_blocked_pct']}% | {r['false_decline_pct']}% | "
                   f"{r['legit_stepped_up_pct']}% | {r['cost_per_10k_inr']:,} |")
    out += ["", "Costs use the illustrative assumptions in `src/costs.py`."]
    return "\n".join(out)


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "reports/sweep"
    rows = [json.load(open(p)) for p in glob.glob(os.path.join(folder, "*.json"))]
    print(build(rows) if rows else "No sweep results found.")
