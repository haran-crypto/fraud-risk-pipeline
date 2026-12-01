"""The decision layer from the flowchart: rules + ML score -> allow / step_up / block."""
import numpy as np

STEP_UP_THRESHOLD = 0.03
BLOCK_THRESHOLD = 0.30


def apply_rules(df):
    """Hard rules that override the model (explainable for merchants)."""
    return (df["failed_attempts_1h"] >= 5) | (df["txn_last_1h"] >= 10)


def decide(df, scores, step_up=STEP_UP_THRESHOLD, block=BLOCK_THRESHOLD):
    scores = np.asarray(scores)
    rule_hit = apply_rules(df).to_numpy()
    decision = np.where(scores >= block, "block",
                np.where(scores >= step_up, "step_up", "allow")).astype(object)
    decision[rule_hit] = "block"
    return decision
