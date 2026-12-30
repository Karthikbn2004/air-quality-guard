"""Input validation and deterministic demo-data generation."""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {
    "timestamp",
    "station_id",
    "latitude",
    "longitude",
    "pm25",
    "temperature",
    "humidity",
}


def validate_readings(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate a readings table and return normalized, sorted data."""
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError("The uploaded CSV has no readings.")

    data = frame.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce", utc=True)
    if data["timestamp"].isna().any():
        raise ValueError("Every timestamp must be a valid date/time.")

    numeric = ["latitude", "longitude", "pm25", "temperature", "humidity"]
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    if data[numeric].isna().any().any():
        raise ValueError("Latitude, longitude, PM2.5, temperature, and humidity must be numeric.")
    if (data["pm25"] < 0).any():
        raise ValueError("PM2.5 readings cannot be negative.")
    if not data["latitude"].between(-90, 90).all() or not data["longitude"].between(-180, 180).all():
        raise ValueError("Latitude or longitude is outside its valid range.")
    if data["station_id"].isna().any() or (data["station_id"].astype(str).str.strip() == "").any():
        raise ValueError("Every row must have a station_id.")

    data["station_id"] = data["station_id"].astype(str)
    return data.sort_values(["station_id", "timestamp"]).reset_index(drop=True)


def make_demo_data(seed: int = 17, hours: int = 96) -> pd.DataFrame:
    """Create reproducible multi-station readings with labeled demo incidents."""
    rng = np.random.default_rng(seed)
    stations = [
        ("Central", 28.6139, 77.2090, 0.0),
        ("North", 28.6810, 77.2210, 3.0),
        ("South", 28.5355, 77.2100, -2.0),
        ("East", 28.6300, 77.2800, 1.5),
    ]
    times = pd.date_range("2025-01-01", periods=hours, freq="h", tz="UTC")
    rows = []
    for index, timestamp in enumerate(times):
        daily = 11 * np.sin(2 * np.pi * index / 24)
        weather = 0.18 * (65 - (58 + 12 * np.sin(2 * np.pi * index / 36)))
        regional_event = 38 <= index <= 41
        for station_id, latitude, longitude, offset in stations:
            value = max(4, 36 + daily + weather + offset + rng.normal(0, 2.2))
            event_type = "normal"
            if regional_event:
                value += 30
                event_type = "regional_event"
            # Isolated abrupt values represent sensor faults in the labeled demo data.
            if station_id == "North" and index == 63:
                value += 105
                event_type = "sensor_fault"
            if station_id == "South" and index == 79:
                value = max(0, value * 0.08)
                event_type = "sensor_fault"
            rows.append(
                {
                    "timestamp": timestamp,
                    "station_id": station_id,
                    "latitude": latitude,
                    "longitude": longitude,
                    "pm25": round(value, 2),
                    "temperature": round(17 + 7 * np.sin(2 * np.pi * index / 24) + rng.normal(0, 1), 2),
                    "humidity": round(58 + 12 * np.sin(2 * np.pi * index / 36) + rng.normal(0, 2), 2),
                    "event_type": event_type,
                }
            )
    return validate_readings(pd.DataFrame(rows))
