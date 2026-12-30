"""Interpretable temporal and cross-station anomaly scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

from airguard.data import validate_readings

MAD_TO_SIGMA = 1.4826
SCORE_THRESHOLD = 3.5


def analyze_readings(
    readings: pd.DataFrame,
    window: int = 12,
    threshold: float = SCORE_THRESHOLD,
) -> pd.DataFrame:
    """Score each reading against its station history and same-time peers.

    The peer comparison is a contextual clue, not proof: a real localized
    pollution event can resemble a faulty sensor when nearby coverage is sparse.
    """
    if window < 4:
        raise ValueError("The history window must be at least 4 readings.")
    if threshold <= 0:
        raise ValueError("The anomaly threshold must be positive.")
    data = validate_readings(readings)
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)

    grouped = data.groupby("station_id", group_keys=False)["pm25"]
    prior = grouped.apply(
        lambda values: values.shift(1).rolling(window=window, min_periods=4)
        .median()
    )
    prior_mad = data.assign(_pm25=data["pm25"]).groupby("station_id", group_keys=False)["_pm25"].apply(
        lambda values: values.shift(1).rolling(window=window, min_periods=4).apply(
            lambda sample: np.median(np.abs(sample - np.median(sample))), raw=True
        )
    )
    data["history_median"] = prior.to_numpy()
    data["history_mad"] = prior_mad.to_numpy()
    data["temporal_score"] = (
        (data["pm25"] - data["history_median"]).abs()
        / (MAD_TO_SIGMA * data["history_mad"].fillna(0).clip(lower=2.5))
    )

    peer_median = data.groupby("timestamp")["pm25"].transform("median")
    peer_mad = data.assign(_peer_delta=(data["pm25"] - peer_median).abs()).groupby("timestamp")[
        "_peer_delta"
    ].transform("median")
    data["peer_median"] = peer_median
    data["peer_score"] = (
        (data["pm25"] - peer_median).abs()
        / (MAD_TO_SIGMA * peer_mad.fillna(0).clip(lower=4.0))
    )
    network = data.groupby("timestamp")["pm25"].median().sort_index()
    network_history = network.shift(1).rolling(window=window, min_periods=4)
    network_median = network_history.median()
    network_mad = network_history.apply(
        lambda sample: np.median(np.abs(sample - np.median(sample))), raw=True
    )
    network_score = (
        (network - network_median).abs()
        / (MAD_TO_SIGMA * network_mad.fillna(0).clip(lower=2.5))
    )
    data["network_score"] = data["timestamp"].map(network_score)
    data["anomaly_score"] = data[["temporal_score", "peer_score", "network_score"]].max(axis=1)

    temporal_anomaly = data["temporal_score"] >= threshold
    peer_anomaly = data["peer_score"] >= threshold
    network_anomaly = data["network_score"] >= threshold
    likely_fault = peer_anomaly & (data["temporal_score"] >= threshold * 0.7)
    data["assessment"] = np.select(
        [
            likely_fault,
            network_anomaly & ~peer_anomaly,
            temporal_anomaly | peer_anomaly,
        ],
        [
            "Likely sensor fault",
            "Possible shared pollution event",
            "Unusual vs nearby stations",
        ],
        default="No anomaly detected",
    )
    data["is_anomaly"] = data["assessment"] != "No anomaly detected"
    data["confidence"] = np.select(
        [temporal_anomaly & peer_anomaly, temporal_anomaly | peer_anomaly],
        ["Higher", "Review"],
        default="—",
    )
    return data.sort_values(["timestamp", "station_id"]).reset_index(drop=True)
