"""Shared scoring logic."""

import numpy as np

from churn.data import validate_features


def risk_segments(scores, threshold):
    return np.select(
        [scores >= threshold, scores >= threshold / 2],
        ["High", "Medium"],
        default="Low",
    )


def score_customers(bundle, frame):
    features = validate_features(frame)
    scores = bundle["pipeline"].predict_proba(features)[:, 1]
    threshold = bundle["threshold"]
    scored = frame.copy()
    scored["churn_probability"] = scores
    scored["risk_segment"] = risk_segments(scores, threshold)
    scored["predicted_churn"] = (scores >= threshold).astype(int)
    return scored
