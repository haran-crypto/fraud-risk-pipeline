"""The decision layer from the flowchart: rules + ML score -> allow / step_up / block."""
import numpy as np

STEP_UP_THRESHOLD = 0.03
BLOCK_THRESHOLD = 0.30


def apply_rules(df):
    """Hard rules that override the model. Only active when those columns exist."""
    if {"failed_attempts_1h", "txn_last_1h"}.issubset(df.columns):
        return ((df["failed_attempts_1h"] >= 5) | (df["txn_last_1h"] >= 10)).to_numpy()
    return np.zeros(len(df), dtype=bool)


def decide(df, scores, step_up=STEP_UP_THRESHOLD, block=BLOCK_THRESHOLD):
    scores = np.asarray(scores)
    rule_hit = apply_rules(df)
    decision = np.where(scores >= block, "block",
                np.where(scores >= step_up, "step_up", "allow")).astype(object)
    decision[rule_hit] = "block"
    return decision
