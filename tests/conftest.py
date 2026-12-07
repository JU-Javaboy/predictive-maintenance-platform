"""Shared test fixtures.

By default the suite never talks to Hugging Face: the model download used by
the API is served a small, real scikit-learn model trained on random data, so
the whole inference path runs offline and deterministically. Set
``C1_TEST_HF_MODEL=1`` to use the real promoted model instead.
"""

import os
import pickle
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from c1_sensor_quality.anomaly_detector import ANOMALY_TYPES, get_detector
from c1_sensor_quality.anomaly_detector import inference as anomaly_inference
from c1_sensor_quality.anomaly_detector.constants import FEATURES
from sklearn.ensemble import RandomForestClassifier

TEST_MODEL_COMMIT_SHA = "0123456789abcdef0123456789abcdef01234567"


def _write_test_model(path: Path) -> Path:
    rng = np.random.default_rng(0)
    features = pd.DataFrame(rng.normal(size=(60, len(FEATURES))), columns=FEATURES)
    labels = np.resize(ANOMALY_TYPES, len(features))
    model = RandomForestClassifier(n_estimators=5, random_state=0).fit(features, labels)
    with path.open("wb") as file:
        pickle.dump(model, file)
    return path


@pytest.fixture(autouse=True, scope="session")
def offline_anomaly_model(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Serve a local test model instead of downloading from Hugging Face."""
    if os.environ.get("C1_TEST_HF_MODEL") == "1":
        yield
        return

    model_path = _write_test_model(tmp_path_factory.mktemp("model") / "anomaly_detector_rf.pkl")

    def fake_download(**_kwargs: Any) -> str:
        return str(model_path)

    class FakeHfApi:
        def model_info(self, **_kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(sha=TEST_MODEL_COMMIT_SHA)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(anomaly_inference, "hf_hub_download", fake_download)
        patch.setattr(anomaly_inference, "HfApi", FakeHfApi)
        get_detector.cache_clear()
        yield
    get_detector.cache_clear()


@pytest.fixture(autouse=True)
def reset_anomaly_detector_history() -> None:
    """Start every test with an empty detector stream.

    The shared detector only accepts batches in chronological order, and tests
    reuse the same timestamps, so its history must not leak between tests.
    Only a detector that is already loaded is reset.
    """
    if get_detector.cache_info().currsize:
        get_detector().reset_history()
