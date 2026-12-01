"""Quality gates. If any of these fail, the GitHub Action fails and the PR is blocked."""
import json
import os
import pandas as pd
import pytest
from src.generate_data import generate
from src.decide import decide

METRICS = "reports/metrics.json"


def test_data_schema_and_fraud_rate():
    df = generate(5_000, seed=1)
    assert df.is_fraud.isin([0, 1]).all()
    assert df.isna().sum().sum() == 0
    assert 0.005 < df.is_fraud.mean() < 0.05


def test_generation_is_reproducible():
    pd.testing.assert_frame_equal(generate(1_000, seed=7), generate(1_000, seed=7))


def test_rule_overrides_model():
    df = generate(10, seed=3)
    df["failed_attempts_1h"] = 9
    out = decide(df, scores=[0.0] * len(df))
    assert (out == "block").all()


@pytest.mark.skipif(not os.path.exists(METRICS), reason="run evaluate first")
def test_model_quality_gate():
    m = json.load(open(METRICS))
    assert m["roc_auc"] >= 0.90, "Model AUC dropped below 0.90"
    if m["dataset"] == "synthetic":
        assert m["false_decline_pct"] <= 1.0, "Too many good customers blocked"
        assert m["fraud_missed_pct"] <= 25.0, "Too much fraud slipping through"
        assert m["fraud_blocked_pct"] >= 35.0, "Too little fraud is being blocked"
