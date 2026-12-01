# Fraud risk pipeline

A small, end-to-end demo of a real-time fraud/risk decision flow, automated with GitHub Actions.

```
payment attempt -> enrich features -> risk score (rules + ML) -> allow | step-up | block -> feedback
```

## Run locally

```bash
pip install -r requirements.txt
python -m src.generate_data     # 1. synthetic transactions -> data/
python -m src.train             # 2. train model -> models/
python -m src.evaluate          # 3. metrics + report -> reports/
python -m pytest -v             # 4. quality gates
```

## What the GitHub Action does

`.github/workflows/fraud-pipeline.yml` runs the same four steps on every push, pull request,
every Monday, and on demand (Actions tab -> Run workflow). The report appears on the run summary page
and the model + metrics are uploaded as a downloadable artifact.

## Quality gates (tests/test_pipeline.py)

The workflow fails (red X, PR blocked) if ROC-AUC < 0.90, false declines > 1%, or missed fraud > 25%.

Note: data is synthetic. Metrics show the pipeline works, not real-world fraud performance.
