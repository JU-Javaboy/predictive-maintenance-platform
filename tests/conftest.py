import pytest
from c1_sensor_quality.anomaly_detector import get_detector


@pytest.fixture(autouse=True)
def reset_anomaly_detector_history() -> None:
    """Start every test with an empty detector stream.

    The shared detector only accepts batches in chronological order, and tests
    reuse the same timestamps, so its history must not leak between tests.
    """
    get_detector().reset_history()
