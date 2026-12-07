"""Load the trained C1 anomaly detector and run inference on raw batches.

The promoted model lives on Hugging Face (``DEFAULT_MODEL_REPO_ID``, revision
``champion``). There is no local default and no fallback: a failed download is a
deployment error, reported with the repository, revision and file it tried.

The saved RandomForest only knows the eight columns in ``FEATURES``. It needs
the frozen parameters from ``imputation_params.json`` and ``constants.py``, plus
the causal ``MachineRepeatIndex`` that carries the 7-day same-machine history.
This module owns both so callers only provide a raw DataFrame.
"""

from __future__ import annotations

import os
import pickle
import threading
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import EntryNotFoundError, HfHubHTTPError, LocalEntryNotFoundError

from ..config import DEFAULT_IMPUTATION_PARAMS_PATH
from .constants import (
    ANOMALY_TYPES,
    DEFAULT_MODEL_REPO_ID,
    DEFAULT_MODEL_REVISION,
    FEATURES,
    MODEL_FILENAME,
    PREDICTION_CONFIDENCE_THRESHOLD,
    REPEAT_WINDOW,
    SENSORS,
)
from .features import load_imputation_params, prepare_frame, validate_imputation_params
from .guardrails import guardrails_prediction
from .utils.values_repeated import MachineRepeatIndex

MODEL_REPO_ENV = "C1_ANOMALY_MODEL_REPO"
MODEL_REVISION_ENV = "C1_ANOMALY_MODEL_REVISION"
IMPUTATION_PARAMS_PATH_ENV = "C1_IMPUTATION_PARAMS_PATH"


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


def _download_model(repo_id: str, revision: str) -> Path:
    """Download the artifact from the Hub, or raise one readable error."""
    try:
        return Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=MODEL_FILENAME,
                revision=revision,
            )
        )
    except (
        EntryNotFoundError,
        HfHubHTTPError,
        LocalEntryNotFoundError,
        OSError,
        ValueError,
    ) as error:
        raise RuntimeError(
            "Could not download the anomaly model from Hugging Face: "
            f"repo={repo_id!r}, revision={revision!r}, file={MODEL_FILENAME!r}. "
            "Check C1_ANOMALY_MODEL_REPO and C1_ANOMALY_MODEL_REVISION, then make "
            "sure the service can reach huggingface.co. "
            f"Original error: {error}"
        ) from error


def _resolve_commit_sha(repo_id: str, revision: str) -> str | None:
    """Return the commit SHA the revision points to, or ``None`` if unknown.

    Traceability must never be the reason a deployment fails to start.
    """
    try:
        info = HfApi().model_info(repo_id=repo_id, revision=revision)
    except (EntryNotFoundError, HfHubHTTPError, LocalEntryNotFoundError, OSError, ValueError):
        return None
    sha = getattr(info, "sha", None)
    return str(sha) if sha else None


def _artifact_sklearn_version(model: Any) -> str:
    """Return the scikit-learn version that pickled ``model``.

    Estimators store it in their pickle state as ``_sklearn_version``. A model
    built in memory has no such marker, so the running version is used.
    """
    getstate = getattr(model, "__getstate__", None)
    if callable(getstate):
        state = getstate()
        version = state.get("_sklearn_version") if isinstance(state, dict) else None
        if isinstance(version, str):
            return version
    return sklearn.__version__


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
        self._labels = labels
        self._n_features = int(getattr(model, "n_features_in_", len(FEATURES)))
        self.repeat_index = repeat_index or MachineRepeatIndex(SENSORS, REPEAT_WINDOW)
        self._last_timestamp: pd.Timestamp | None = None
        self._lock = threading.Lock()

        # Loading provenance. ``load`` fills the Hub fields; a detector built
        # directly in memory keeps them empty.
        self._repo_id: str | None = None
        self._revision: str | None = None
        self._commit_sha: str | None = None
        self._filename: str | None = None
        self._sklearn_version = _artifact_sklearn_version(model)
        self._source = "memory"

    @classmethod
    def load(
        cls,
        *,
        repo_id: str | None = None,
        revision: str | None = None,
        imputation_params_path: str | Path | None = None,
    ) -> AnomalyDetector:
        """Download the promoted model from Hugging Face and load the shared settings.

        ``repo_id`` and ``revision`` override the defaults; when omitted, the
        repository comes from ``C1_ANOMALY_MODEL_REPO`` (default
        ``DEFAULT_MODEL_REPO_ID``) and the revision from
        ``C1_ANOMALY_MODEL_REVISION`` (default ``DEFAULT_MODEL_REVISION``, the
        mutable ``champion`` tag). The shared preprocessing settings still come
        from ``imputation_params_path`` or ``C1_IMPUTATION_PARAMS_PATH``.

        The resolved commit SHA is recorded for traceability. If the Hub cannot
        report it, loading continues and the SHA stays ``None``. Only load
        trusted pickle files: this repository is the only intended source.
        """
        resolved_repo_id = repo_id or os.environ.get(MODEL_REPO_ENV, DEFAULT_MODEL_REPO_ID)
        resolved_revision = revision or os.environ.get(MODEL_REVISION_ENV, DEFAULT_MODEL_REVISION)
        model_path = _download_model(resolved_repo_id, resolved_revision)

        with model_path.open("rb") as file:
            model = pickle.load(file)

        resolved_params = Path(
            imputation_params_path
            or os.environ.get(IMPUTATION_PARAMS_PATH_ENV, DEFAULT_IMPUTATION_PARAMS_PATH)
        )
        imputation_params = load_imputation_params(resolved_params)

        detector = cls(model, imputation_params)
        detector._repo_id = resolved_repo_id
        detector._revision = resolved_revision
        detector._commit_sha = _resolve_commit_sha(resolved_repo_id, resolved_revision)
        detector._filename = MODEL_FILENAME
        detector._source = "huggingface"

        if detector.sklearn_version != sklearn.__version__:
            warnings.warn(
                "The anomaly model was pickled with scikit-learn "
                f"{detector.sklearn_version} but this service runs "
                f"{sklearn.__version__}. Install the matching version or the "
                "pickle may fail to load or return wrong predictions.",
                RuntimeWarning,
                stacklevel=2,
            )

        return detector

    @property
    def labels(self) -> list[str]:
        """Class labels produced by the model, in probability-column order."""
        return list(self._labels)

    @property
    def n_features(self) -> int:
        """Number of input features the model expects."""
        return self._n_features

    @property
    def repo_id(self) -> str | None:
        """Hugging Face repository the artifact came from, if any."""
        return self._repo_id

    @property
    def revision(self) -> str | None:
        """Requested Hugging Face revision (tag or commit), if any."""
        return self._revision

    @property
    def commit_sha(self) -> str | None:
        """Commit SHA the requested revision resolved to, if the Hub reported it."""
        return self._commit_sha

    @property
    def filename(self) -> str | None:
        """Artifact file name inside the repository, if loaded from the Hub."""
        return self._filename

    @property
    def sklearn_version(self) -> str:
        """scikit-learn version that pickled the model."""
        return self._sklearn_version

    @property
    def source(self) -> str:
        """``"huggingface"`` for ``load``, ``"memory"`` for direct construction."""
        return self._source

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
