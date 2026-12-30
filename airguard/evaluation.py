"""Simple labeled-data evaluation helpers for the demo dataset."""

from __future__ import annotations

import pandas as pd


def evaluate_labeled_results(results: pd.DataFrame) -> dict[str, float | int]:
    """Return binary anomaly metrics when event_type labels are present."""
    if "event_type" not in results.columns:
        raise ValueError("Evaluation requires an event_type column.")
    truth = results["event_type"].isin(["regional_event", "sensor_fault"])
    predicted = results["is_anomaly"].astype(bool)
    true_positive = int((truth & predicted).sum())
    false_positive = int((~truth & predicted).sum())
    false_negative = int((truth & ~predicted).sum())
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
    }
