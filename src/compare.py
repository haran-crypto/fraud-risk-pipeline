"""Compare this run with the committed baseline and write a pull-request comment (stdlib only)."""
import json
import os

MARKER = "<!-- fraud-pipeline-report -->"
# key, label, higher_is_better, tolerance, format
ROWS = [
    ("roc_auc", "ROC-AUC", True, 0.001, "{:.4f}"),
    ("pr_auc", "PR-AUC", True, 0.005, "{:.4f}"),
    ("fraud_blocked_pct", "Fraud blocked %", True, 0.1, "{:.2f}"),
    ("fraud_missed_pct", "Fraud missed %", False, 0.1, "{:.2f}"),
    ("false_decline_pct", "False declines %", False, 0.05, "{:.2f}"),
    ("legit_stepped_up_pct", "Good customers challenged %", False, 0.1, "{:.2f}"),
    ("cost_per_10k_inr", "Est. cost per 10k txns (INR)", False, 25, "{:,.0f}"),
]


def render(cur, base=None):
    comparable = base is not None and base.get("dataset") == cur.get("dataset")
    lines = [MARKER, "### Fraud pipeline report", ""]
    worse = better = 0
    if comparable:
        lines += ["| Metric | Baseline (main) | This change | Result |", "|---|---|---|---|"]
        for key, label, hib, tol, fmt in ROWS:
            c, b = cur[key], base[key]
            d = c - b
            if abs(d) <= tol:
                verdict = "unchanged"
            elif (d > 0) == hib:
                verdict, better = "improved", better + 1
            else:
                verdict, worse = "regressed", worse + 1
            lines.append(f"| {label} | {fmt.format(b)} | {fmt.format(c)} | {verdict} |")
        lines.append("")
        if worse:
            lines.append(f"**{worse} metric(s) regressed.** Check before merging.")
        elif better:
            lines.append(f"**{better} metric(s) improved, none regressed.**")
        else:
            lines.append("No meaningful change versus main.")
    else:
        lines += ["| Metric | This change |", "|---|---|"]
        for key, label, _, _, fmt in ROWS:
            lines.append(f"| {label} | {fmt.format(cur[key])} |")
        lines += ["", "No comparable baseline for this data source."]
    t = cur["thresholds"]
    lines += ["", f"Data: {cur['dataset']} | step-up {t['step_up']} | block {t['block']}"]
    return "\n".join(lines)


if __name__ == "__main__":
    cur = json.load(open("reports/metrics.json"))
    base = json.load(open("baseline/metrics.json")) if os.path.exists("baseline/metrics.json") else None
    md = render(cur, base)
    with open("reports/pr_comment.md", "w") as f:
        f.write(md)
    print(md)
