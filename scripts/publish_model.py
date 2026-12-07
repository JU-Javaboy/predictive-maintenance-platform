"""Publishes the trained C1 anomaly model to Hugging Face.

The service downloads the promoted artifact from the Hub; no pickle is
committed to Git. This script reads the local, untracked
``models/anomaly_detector_rf.pkl``, validates it, commits it with the model card
and moves the ``champion`` tag to the new commit:

    uv run python scripts/publish_model.py \
        --message "Retrain C1 detector on anomaly-detection f672bcce"
    uv run python scripts/publish_model.py \
        --tag champion --repo-id ragjunior/maintenance-sensor-anomaly-predictor \
        --message "Retrain C1 detector"
    uv run python scripts/publish_model.py \
        --message "Retrain C1 detector" \
        --notes "Dataset commit f672bcce; macro F1 1.000 on validation."

Promotion is moving ``champion``; rollback is moving it back. The script refuses
to publish a model whose estimator, labels, feature order or scikit-learn
version does not match the service's contract.
"""

import argparse
import pickle
import sys
from collections.abc import Sequence
from pathlib import Path

import sklearn
from c1_sensor_quality.anomaly_detector.constants import (
    ANOMALY_TYPES,
    DEFAULT_MODEL_REPO_ID,
    DEFAULT_MODEL_REVISION,
    FEATURES,
    MODEL_FILENAME,
)
from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.utils import RevisionNotFoundError
from sklearn.ensemble import RandomForestClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_MODEL_PATH = PROJECT_ROOT / "models" / MODEL_FILENAME
CARD_PATH = PROJECT_ROOT / "docs" / "huggingface-model-card.md"
CARD_PATH_IN_REPO = "README.md"


def pickled_sklearn_version(model: RandomForestClassifier) -> str | None:
    """Return the scikit-learn version recorded in the estimator's pickle state."""
    state = model.__getstate__()
    version = state.get("_sklearn_version") if isinstance(state, dict) else None
    return version if isinstance(version, str) else None


def validate_model(model: object) -> None:
    """Raise ``TypeError`` or ``ValueError`` unless ``model`` matches the contract."""
    if not isinstance(model, RandomForestClassifier):
        raise TypeError(f"Expected a RandomForestClassifier, found {type(model).__name__}.")

    unknown_labels = {str(label) for label in model.classes_} - set(ANOMALY_TYPES)
    if unknown_labels:
        raise ValueError(f"The model produces unknown labels: {sorted(unknown_labels)}")

    features = getattr(model, "feature_names_in_", None)
    if features is None or list(features) != list(FEATURES):
        raise ValueError(
            "The model was trained on different features than FEATURES. "
            f"Model: {None if features is None else list(features)}. Code: {FEATURES}."
        )

    artifact_version = pickled_sklearn_version(model)
    if artifact_version != sklearn.__version__:
        raise ValueError(
            "The model was pickled with scikit-learn "
            f"{artifact_version or 'unknown'} but this environment runs "
            f"{sklearn.__version__}. Refusing to publish a version mismatch."
        )


def load_model(path: Path) -> RandomForestClassifier:
    """Read and validate the local pickle."""
    with path.open("rb") as file:
        model = pickle.load(file)
    validate_model(model)
    return model


def build_commit_message(message: str, notes: str | None = None) -> str:
    """Return the commit subject, followed by the notes as the commit body."""
    subject = message.strip()
    if not subject:
        raise ValueError("The commit message must not be empty.")

    body = notes.strip() if notes else ""
    return f"{subject}\n\n{body}" if body else subject


def move_tag(api: HfApi, repo_id: str, tag: str, revision: str) -> None:
    """Point ``tag`` at ``revision``. A tag that does not exist yet is created."""
    try:
        api.delete_tag(repo_id=repo_id, tag=tag, repo_type="model")
    except RevisionNotFoundError:
        pass
    api.create_tag(repo_id=repo_id, tag=tag, revision=revision, repo_type="model")


def publish(
    model_path: Path,
    repo_id: str,
    tag: str,
    message: str,
    notes: str | None = None,
) -> str:
    """Commit the pickle and the model card, then move ``tag`` to that commit."""
    api = HfApi()
    commit = api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=[
            CommitOperationAdd(path_in_repo=MODEL_FILENAME, path_or_fileobj=str(model_path)),
            CommitOperationAdd(path_in_repo=CARD_PATH_IN_REPO, path_or_fileobj=str(CARD_PATH)),
        ],
        commit_message=build_commit_message(message, notes),
    )
    move_tag(api, repo_id, tag, commit.oid)
    return commit.oid


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Publish the trained C1 anomaly model to Hugging Face."
    )
    parser.add_argument(
        "--tag",
        default=DEFAULT_MODEL_REVISION,
        help=f"tag to move to the new commit (default: {DEFAULT_MODEL_REVISION})",
    )
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_MODEL_REPO_ID,
        help=f"model repository (default: {DEFAULT_MODEL_REPO_ID})",
    )
    parser.add_argument(
        "--message",
        required=True,
        help="commit subject naming the new model version (required)",
    )
    parser.add_argument(
        "--notes",
        help="optional commit body describing what changed in this version",
    )
    args = parser.parse_args(argv)

    if not args.message.strip():
        print("The commit message must not be empty.")
        return 1

    if not LOCAL_MODEL_PATH.is_file():
        print(f"Model file not found: {LOCAL_MODEL_PATH}")
        return 1

    try:
        load_model(LOCAL_MODEL_PATH)
    except (TypeError, ValueError, OSError, pickle.UnpicklingError) as error:
        print(f"Model rejected. {error}")
        return 1

    revision = publish(
        LOCAL_MODEL_PATH,
        repo_id=args.repo_id,
        tag=args.tag,
        message=args.message,
        notes=args.notes,
    )
    print(f"Published {MODEL_FILENAME} and moved the '{args.tag}' tag to {revision}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
