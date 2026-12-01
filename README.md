# Fraud risk pipeline

An end-to-end demo of a real-time fraud/risk decision flow, automated with GitHub Actions.

```
payment attempt -> enrich features -> risk score (rules + ML) -> allow | step-up | block -> feedback
```

## Run locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.generate_data     # synthetic data  (add: --source real  for the public dataset)
python -m src.train
python -m src.evaluate
python -m src.compare           # diff vs baseline/metrics.json
python -m src.build_site        # demo page -> site_build/index.html (open it in a browser)
python -m pytest -v
```

## What the workflow does (.github/workflows/fraud-pipeline.yml)

| Job | What it does |
|---|---|
| `pipeline` | generate, train, evaluate, compare with baseline, run quality gates, build demo page, comment on PRs |
| `sweep` | matrix: 4 threshold pairs evaluated in parallel on the trained model |
| `sweep-summary` | merges matrix results into one table (lowest estimated cost marked) |
| `deploy-pages` | publishes the interactive demo to GitHub Pages (main branch only) |

Manual run with options: `gh workflow run fraud-pipeline.yml -f dataset=real`

## Quality gates (tests/)

On synthetic data the workflow fails if ROC-AUC < 0.90, false declines > 1%, missed fraud > 25%, or blocked fraud < 35%.
For the real dataset only the AUC gate applies until you have tuned thresholds for it.

## Updating the baseline

`baseline/metrics.json` is what pull requests are compared against. After an intentional improvement is merged:

```bash
gh run download <run-id> -n fraud-pipeline-output -D /tmp/out
cp /tmp/out/reports/metrics.json baseline/metrics.json
```

## Notes

- Costs in `src/costs.py` are illustrative. Replace them with a merchant's real numbers.
- Synthetic data shows the pipeline works, not real-world performance.
- The real dataset (OpenML "creditcard", anonymised PCA features) has no velocity/device signals, so expect to retune.
