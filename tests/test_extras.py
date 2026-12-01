import os
import pytest
from src.costs import cost_per_10k
from src.compare import render, MARKER
from src.sweep_summary import build as build_sweep

MODEL = "models/model.joblib"


def metrics(**kw):
    m = {"dataset": "synthetic", "roc_auc": 0.93, "pr_auc": 0.52, "fraud_blocked_pct": 44.0,
         "fraud_missed_pct": 20.0, "false_decline_pct": 0.5, "legit_stepped_up_pct": 6.0,
         "cost_per_10k_inr": 1000, "thresholds": {"step_up": 0.03, "block": 0.3}}
    m.update(kw)
    return m


def test_cost_model():
    assert cost_per_10k(10_000, 0, 0, 0) == 0
    assert cost_per_10k(10_000, 1, 0, 0) > 0
    assert cost_per_10k(10_000, 2, 0, 0) == 2 * cost_per_10k(10_000, 1, 0, 0)


def test_compare_flags_regression_and_improvement():
    worse = render(metrics(fraud_missed_pct=40.0), metrics())
    assert MARKER in worse and "regressed" in worse
    better = render(metrics(fraud_missed_pct=10.0), metrics())
    assert "improved" in better and "metric(s) regressed" not in better


def test_compare_without_baseline():
    assert "No comparable baseline" in render(metrics(), None)
    assert "No comparable baseline" in render(metrics(), metrics(dataset="real"))


def test_sweep_marks_lowest_cost():
    a, b = metrics(tag="a", cost_per_10k_inr=500), metrics(tag="b", cost_per_10k_inr=900)
    md = build_sweep([b, a])
    assert "a (lowest cost)" in md and "b (lowest cost)" not in md


@pytest.mark.skipif(not os.path.exists(MODEL), reason="train first")
def test_site_builds(tmp_path):
    from src.build_site import build
    path = build(MODEL, str(tmp_path))
    html = open(path).read()
    assert "__DATA__" not in html and "<svg" in html and "const D = {" in html
