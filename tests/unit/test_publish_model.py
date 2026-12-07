"""Tests for publishing the trained anomaly model to Hugging Face.

No network: the Hugging Face API is replaced by a fake that records commits and
tag moves. The validation tests build a real (tiny) RandomForest so they exercise
the same estimator contract the script checks before uploading.
"""

import pickle
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import publish_model
import pytest
from c1_sensor_quality.anomaly_detector.constants import (
    FEATURES,
    MODEL_FILENAME,
)
from huggingface_hub import CommitOperationAdd
from sklearn.ensemble import RandomForestClassifier


class TagNotFoundError(Exception):
    """Stand-in for ``huggingface_hub.utils.RevisionNotFoundError``."""


class FakeApi:
    """Records the calls the script makes instead of contacting Hugging Face."""

    def __init__(self) -> None:
        self.deleted_tags: list[tuple[str, str, str]] = []
        self.created_tags: list[tuple[str, str, str, str]] = []
        self.commits: list[dict] = []

    def delete_tag(self, *, repo_id: str, tag: str, repo_type: str) -> None:
        self.deleted_tags.append((repo_id, tag, repo_type))
        raise TagNotFoundError(tag)

    def create_commit(
        self,
        *,
        repo_id: str,
        repo_type: str,
        operations: list,
        commit_message: str,
    ) -> SimpleNamespace:
        self.commits.append(
            {
                "repo_id": repo_id,
                "repo_type": repo_type,
                "operations": operations,
                "commit_message": commit_message,
            }
        )
        return SimpleNamespace(oid="model-commit-sha")

    def create_tag(self, *, repo_id: str, tag: str, revision: str, repo_type: str) -> None:
        self.created_tags.append((repo_id, tag, revision, repo_type))


class OldRandomForest(RandomForestClassifier):
    """A model that claims it was pickled by an older scikit-learn."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._sklearn_version = "0.0.1"


@pytest.fixture
def fake_api(monkeypatch: pytest.MonkeyPatch) -> FakeApi:
    api = FakeApi()
    monkeypatch.setattr(publish_model, "HfApi", lambda: api)
    monkeypatch.setattr(publish_model, "RevisionNotFoundError", TagNotFoundError)
    return api


def _fitted_model(
    columns: list[str] | None = None,
    labels: list[str] | None = None,
) -> RandomForestClassifier:
    """A one-tree classifier trained on three rows, enough to set the contract."""
    frame = pd.DataFrame({column: [0.0, 1.0, 2.0] for column in columns or FEATURES})
    target = labels or ["normal", "sensor_frozen", "sensor_spike"]
    model = RandomForestClassifier(n_estimators=1, random_state=0)
    model.fit(frame, target)
    return model


def test_validate_model_accepts_the_service_contract() -> None:
    publish_model.validate_model(_fitted_model())


def test_validate_model_rejects_a_non_estimator() -> None:
    with pytest.raises(TypeError, match="Expected a RandomForestClassifier"):
        publish_model.validate_model(object())


def test_validate_model_rejects_unknown_labels() -> None:
    model = _fitted_model(labels=["normal", "sensor_frozen", "mystery"])

    with pytest.raises(ValueError, match="unknown labels"):
        publish_model.validate_model(model)


def test_validate_model_rejects_a_different_feature_order() -> None:
    model = _fitted_model(columns=list(reversed(FEATURES)))

    with pytest.raises(ValueError, match="different features"):
        publish_model.validate_model(model)


def test_validate_model_rejects_a_sklearn_version_mismatch() -> None:
    model = OldRandomForest(n_estimators=1, random_state=0)
    model.fit(
        pd.DataFrame({column: [0.0, 1.0, 2.0] for column in FEATURES}),
        ["normal", "sensor_frozen", "sensor_spike"],
    )

    with pytest.raises(ValueError, match="Refusing to publish a version mismatch"):
        publish_model.validate_model(model)


def test_publish_commits_the_pickle_and_card_then_moves_the_tag(
    tmp_path: Path, fake_api: FakeApi
) -> None:
    model_path = tmp_path / MODEL_FILENAME
    model_path.write_bytes(b"pickle")

    revision = publish_model.publish(
        model_path,
        repo_id="owner/model",
        tag="champion",
        message="Publish the C1 anomaly detector",
    )

    assert revision == "model-commit-sha"
    assert len(fake_api.commits) == 1
    commit = fake_api.commits[0]
    assert commit["repo_id"] == "owner/model"
    assert commit["repo_type"] == "model"
    assert commit["commit_message"] == "Publish the C1 anomaly detector"

    operations = commit["operations"]
    assert len(operations) == 2
    assert all(isinstance(operation, CommitOperationAdd) for operation in operations)
    assert operations[0].path_in_repo == MODEL_FILENAME
    assert str(operations[0].path_or_fileobj) == str(model_path)
    assert operations[1].path_in_repo == publish_model.CARD_PATH_IN_REPO
    assert str(operations[1].path_or_fileobj) == str(publish_model.CARD_PATH)

    assert fake_api.deleted_tags == [("owner/model", "champion", "model")]
    assert fake_api.created_tags == [
        ("owner/model", "champion", "model-commit-sha", "model"),
    ]


def test_publish_uses_a_custom_message_and_notes(tmp_path: Path, fake_api: FakeApi) -> None:
    model_path = tmp_path / MODEL_FILENAME
    model_path.write_bytes(b"pickle")

    publish_model.publish(
        model_path,
        repo_id="owner/model",
        tag="champion",
        message="Retrain C1 detector",
        notes="Dataset commit f672bcce; macro F1 1.000 on validation.",
    )

    assert fake_api.commits[0]["commit_message"] == (
        "Retrain C1 detector\n\nDataset commit f672bcce; macro F1 1.000 on validation."
    )


@pytest.mark.parametrize("notes", [None, "", "   "])
def test_build_commit_message_omits_blank_notes(notes: str | None) -> None:
    message = publish_model.build_commit_message("Retrain C1 detector", notes)

    assert message == "Retrain C1 detector"


def test_build_commit_message_rejects_an_empty_subject() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        publish_model.build_commit_message("   ")


def test_main_forwards_message_and_notes(
    tmp_path: Path, fake_api: FakeApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path = tmp_path / MODEL_FILENAME
    with model_path.open("wb") as file:
        pickle.dump(_fitted_model(), file)
    monkeypatch.setattr(publish_model, "LOCAL_MODEL_PATH", model_path)

    exit_code = publish_model.main(
        [
            "--message",
            "Retrain C1 detector",
            "--notes",
            "Dataset commit f672bcce.",
        ]
    )

    assert exit_code == 0
    assert fake_api.commits[0]["commit_message"] == (
        "Retrain C1 detector\n\nDataset commit f672bcce."
    )


def test_main_requires_a_commit_message(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        publish_model.main([])

    assert error.value.code == 2
    assert "--message" in capsys.readouterr().err


def test_main_rejects_an_empty_commit_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(publish_model, "LOCAL_MODEL_PATH", Path("missing.pkl"))

    assert publish_model.main(["--message", "   "]) == 1
    assert "must not be empty" in capsys.readouterr().out


def test_main_stops_when_the_local_model_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(publish_model, "LOCAL_MODEL_PATH", tmp_path / "missing.pkl")

    assert publish_model.main(["--message", "Retrain C1 detector"]) == 1
    assert "Model file not found" in capsys.readouterr().out


def test_main_stops_when_the_local_model_is_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    model_path = tmp_path / "model.pkl"
    with model_path.open("wb") as file:
        pickle.dump(object(), file)
    monkeypatch.setattr(publish_model, "LOCAL_MODEL_PATH", model_path)

    assert publish_model.main(["--message", "Retrain C1 detector"]) == 1
    assert "Model rejected" in capsys.readouterr().out
