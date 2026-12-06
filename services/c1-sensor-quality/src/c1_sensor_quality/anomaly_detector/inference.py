"""Load the trained C1 anomaly detector and run inference on raw batches.

The saved RandomForest only knows the eight columns in ``FEATURES``. It needs
the frozen parameters from ``imputation_params.json`` and ``constants.py``, plus
the causal ``MachineRepeatIndex`` that carries the 7-day same-machine history.
This module owns both so callers only provide a raw DataFrame.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import DEFAULT_IMPUTATION_PARAMS_PATH
from .constants import (
    ANOMALY_TYPES,
    DEFAULT_MODEL_PATH,
    FEATURES,
    PREDICTION_CONFIDENCE_THRESHOLD,
    REPEAT_WINDOW,
    SENSORS,
)
from .features import load_imputation_params, prepare_frame, validate_imputation_params
from .guardrails import guardrails_prediction
from .utils.values_repeated import MachineRepeatIndex

MODEL_PATH_ENV = "C1_ANOMALY_MODEL_PATH"
IMPUTATION_PARAMS_PATH_ENV = "C1_IMPUTATION_PARAMS_PATH"


def _resolve_path(explicit: str | Path | None, env_var: str, default: Path) -> Path:
    """Explicit argument first, then environment override, then repository default."""
    if explicit is not None:
        return Path(explicit)
    return Path(os.environ.get(env_var, default))


class OutOfOrderBatchError(ValueError):
    """A batch starts before the previous batch ended.

    The 7-day same-machine history only looks at the past, so batches must
    arrive in chronological order. Subclasses ``ValueError`` so existing callers
    that catch ``ValueError`` keep working.
    """

    def __init__(self, earliest: pd.Timestamp, last_timestamp: pd.Timestamp):
        self.earliest = earliest
        self.last_timestamp = last_timestamp
        super().__init__(
            "Batches must be scored in chronological order: this batch starts "
            f"at {earliest}, before the previous batch ended at "
            f"{last_timestamp}. Call reset_history() to start over."
        )


def model_manifest_path(model_path: Path) -> Path:
    """The version manifest lives next to the model: ``<name>.pkl`` -> ``<name>.json``."""
    return model_path.with_suffix(".json")


def load_model_manifest(model_path: Path) -> dict[str, Any] | None:
    """Read the model's version manifest, or ``None`` when the model has none."""
    manifest_path = model_manifest_path(model_path)
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in ("name", "version"):
        if not isinstance(manifest.get(key), str) or not manifest[key]:
            raise ValueError(f"Model manifest {manifest_path} has no '{key}'.")
    return manifest


class AnomalyDetector:
    """Stateful wrapper around the trained model and its frozen preprocessing.

    ``predict`` (or ``score``) must be called in chronological order because the
    repeat index only looks at the past. A batch that starts before the previous
    batch raises ``ValueError`` instead of silently corrupting the history.

    The detector is thread-safe: inference requests are serialised while the
    repeat index is updated, then scored. One detector should be reused for the
    whole stream; ``reset_history`` starts a new one.
    """

    def __init__(
        self,
        model: Any,
        imputation_params: dict[str, Any],
        repeat_index: MachineRepeatIndex | None = None,
    ):
        validate_imputation_params(imputation_params)

        model_features = getattr(model, "feature_names_in_", None)
        if model_features is not None and list(model_features) != list(FEATURES):
            raise ValueError(
                "The model was trained on different features than FEATURES. "
                f"Model: {list(model_features)}. Code: {FEATURES}."
            )

        labels = [str(label) for label in getattr(model, "classes_", ANOMALY_TYPES)]
        unknown_labels = set(labels) - set(ANOMALY_TYPES)
        if unknown_labels:
            raise ValueError(f"Model produces unknown labels: {sorted(unknown_labels)}")

        self.model = model
        self.imputation_params = imputation_params
        self.labels = labels
        #: Version manifest stored next to the model file (``None`` if absent).
        self.manifest: dict[str, Any] | None = None
        #: SHA-256 of the model file actually loaded (``None`` if not loaded from disk).
        self.artifact_sha256: str | None = None
        self.repeat_index = repeat_index or MachineRepeatIndex(SENSORS, REPEAT_WINDOW)
        self._last_timestamp: pd.Timestamp | None = None
        self._lock = threading.Lock()

    @classmethod
    def load(
        cls,
        model_path: str | Path | None = None,
        imputation_params_path: str | Path | None = None,
    ) -> AnomalyDetector:
        """Load the pickled model and the shared imputation settings from disk.

        Paths can be passed explicitly or overridden with the
        ``C1_ANOMALY_MODEL_PATH`` and ``C1_IMPUTATION_PARAMS_PATH``
        environment variables. Only load trusted pickle files.
        """
        resolved_model = _resolve_path(model_path, MODEL_PATH_ENV, DEFAULT_MODEL_PATH)
        resolved_params = _resolve_path(
            imputation_params_path, IMPUTATION_PARAMS_PATH_ENV, DEFAULT_IMPUTATION_PARAMS_PATH
        )

        if not resolved_model.is_file():
            raise FileNotFoundError(
                f"Anomaly model not found: {resolved_model}. Train it or set C1_ANOMALY_MODEL_PATH."
            )
        artifact = resolved_model.read_bytes()
        model = pickle.loads(artifact)

        imputation_params = load_imputation_params(resolved_params)
        detector = cls(model, imputation_params)
        detector.artifact_sha256 = hashlib.sha256(artifact).hexdigest()
        detector.manifest = load_model_manifest(resolved_model)
        return detector

    @property
    def artifact_verified(self) -> bool:
        """True when the loaded file matches the checksum recorded in its manifest."""
        if self.manifest is None or self.artifact_sha256 is None:
            return False
        recorded = self.manifest.get("artifact", {}).get("sha256")
        return recorded == self.artifact_sha256

    def reset_history(self) -> None:
        """Forget the same-machine repetition history (start of a new stream)."""
        with self._lock:
            self.repeat_index = MachineRepeatIndex(SENSORS, REPEAT_WINDOW)
            self._last_timestamp = None

    @property
    def last_timestamp(self) -> pd.Timestamp | None:
        """Latest timestamp scored so far, or ``None`` for a fresh stream."""
        return self._last_timestamp

    def ensure_chronological(self, timestamps: pd.Series) -> None:
        """Raise ``OutOfOrderBatchError`` if ``timestamps`` start before the last scored one.

        Call it before doing any work for a batch, so an out-of-order batch is
        refused before it changes any state.
        """
        if self._last_timestamp is None or timestamps.empty:
            return
        earliest = timestamps.min()
        if pd.notna(earliest) and earliest < self._last_timestamp:
            raise OutOfOrderBatchError(earliest, self._last_timestamp)

    def _prepare(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Update the repeat history and return the full prepared frame."""
        with self._lock:
            timestamps = (
                pd.to_datetime(frame["timestamp"]) if "timestamp" in frame.columns else None
            )
            if timestamps is not None:
                self.ensure_chronological(timestamps)

            prepared = prepare_frame(frame, self.imputation_params, self.repeat_index)

            if timestamps is not None and len(timestamps) > 0:
                self._last_timestamp = timestamps.max()
            return prepared

    def _predict_prepared(self, prepared: pd.DataFrame) -> pd.DataFrame:
        """Score an already-prepared frame. Does not touch the repeat history."""
        columns = [
            "anomaly_type",
            "anomaly_confidence",
            *[f"probability_{label}" for label in self.labels],
        ]
        if prepared.empty:
            return pd.DataFrame(columns=columns, index=prepared.index)

        probabilities = self.model.predict_proba(prepared[FEATURES])
        labels = np.asarray(self.labels, dtype=object)

        result = pd.DataFrame(
            {
                "anomaly_type": labels[probabilities.argmax(axis=1)],
                "anomaly_confidence": probabilities.max(axis=1),
            },
            index=prepared.index,
        )
        for position, label in enumerate(self.labels):
            result[f"probability_{label}"] = probabilities[:, position]
        return result

    def _apply_guardrails(self, prepared: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
        """Replace low-confidence rows that a deterministic rule recognises.

        Only rows at or below ``PREDICTION_CONFIDENCE_THRESHOLD`` are offered to
        the rules. A low-confidence row that no rule recognises keeps the
        model's prediction instead of becoming NaN.
        """
        low_confidence = (
            predictions["anomaly_confidence"].to_numpy() <= PREDICTION_CONFIDENCE_THRESHOLD
        )
        if not low_confidence.any():
            return predictions

        rule_predictions = guardrails_prediction(prepared.iloc[low_confidence])
        recognised = rule_predictions["anomaly_type"].notna().to_numpy()
        if not recognised.any():
            return predictions

        # Positional assignment keeps duplicated input indexes aligned.
        target_rows = np.flatnonzero(low_confidence)[recognised]
        predictions.iloc[target_rows] = rule_predictions.loc[
            recognised, predictions.columns
        ].to_numpy()
        return predictions

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return one prediction per input row.

        Columns: ``anomaly_type`` (predicted label), ``anomaly_confidence``
        (probability of that label) and ``probability_<label>`` for each class.
        The returned index is the input index.

        Rows whose model confidence does not clear the threshold are re-scored
        by the deterministic guardrails when a rule recognises them.
        """
        prepared = self._prepare(frame)
        predictions = self._predict_prepared(prepared)
        return self._apply_guardrails(prepared, predictions)

    def score(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return the prepared frame (features + evidence) with its predictions.

        Prediction columns are prefixed so a ground-truth ``anomaly_type``
        column in the input is preserved for evaluation. The guardrails apply
        here too, so ``score`` and ``predict`` return the same verdicts.
        """
        prepared = self._prepare(frame)
        predictions = self._apply_guardrails(prepared, self._predict_prepared(prepared)).rename(
            columns={
                "anomaly_type": "predicted_anomaly_type",
                "anomaly_confidence": "predicted_confidence",
            }
        )
        return prepared.join(predictions)
