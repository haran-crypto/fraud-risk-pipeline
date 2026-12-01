# Fraud risk pipeline report

| Metric | Value |
|---|---|
| ROC-AUC | 0.9315 |
| PR-AUC | 0.5195 |
| Test rows | 12,500 (249 fraud) |

## Decision outcomes

| | Allow | Step-up | Block |
|---|---|---|---|
| Fraud transactions | 20.48% (missed) | 35.74% | 43.78% |
| Legit transactions | 92.83% | 6.6% | 0.57% (false decline) |

Thresholds: step-up at 0.03, block at 0.3.
