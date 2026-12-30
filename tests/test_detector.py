import pandas as pd
import pytest

from airguard.data import make_demo_data, validate_readings
from airguard.detector import analyze_readings


def test_demo_data_flags_injected_sensor_faults():
    result = analyze_readings(make_demo_data(), window=12)
    faults = result[result["event_type"] == "sensor_fault"]
    assert len(faults) == 2
    assert (faults["assessment"] == "Likely sensor fault").all()


def test_demo_data_recognizes_shared_event_as_possible_pollution():
    result = analyze_readings(make_demo_data(), window=12)
    event = result[result["event_type"] == "regional_event"]
    assert len(event) > 0
    assert (event["assessment"] == "Possible shared pollution event").any()
    assert not (event["assessment"] == "Likely sensor fault").any()


def test_validation_rejects_missing_required_columns():
    with pytest.raises(ValueError, match="missing required columns"):
        validate_readings(pd.DataFrame({"timestamp": ["2025-01-01"]}))


def test_window_must_be_at_least_four():
    with pytest.raises(ValueError, match="at least 4"):
        analyze_readings(make_demo_data(), window=3)
