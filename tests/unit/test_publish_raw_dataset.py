"""Tests for publishing the flattened raw dataset to Hugging Face.

No network: the Hugging Face API is replaced by a fake that records commits and
tag moves, so these tests pin the wire format of the flattened CSV and the
operations the script sends.
"""

from pathlib import Path
from types import SimpleNamespace

import publish_raw_dataset
import pytest
from huggingface_hub import CommitOperationAdd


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
        return SimpleNamespace(oid="raw-commit-sha")

    def create_tag(self, *, repo_id: str, tag: str, revision: str, repo_type: str) -> None:
        self.created_tags.append((repo_id, tag, revision, repo_type))


@pytest.fixture
def fake_api(monkeypatch: pytest.MonkeyPatch) -> FakeApi:
    api = FakeApi()
    monkeypatch.setattr(publish_raw_dataset, "HfApi", lambda: api)
    monkeypatch.setattr(publish_raw_dataset, "RevisionNotFoundError", TagNotFoundError)
    return api


def test_flatten_csv_removes_only_the_outer_quotes(tmp_path: Path) -> None:
    source = tmp_path / "raw.csv"
    source.write_text(
        '"timestamp,machine_id,important_features"\n'
        '"2012-01-14 00:00:00,M001,""vibration,rpm"""\n'
        "2012-01-14 01:00:00,M002,pressure\n",
        encoding="utf-8",
    )
    destination = tmp_path / "flat.csv"

    publish_raw_dataset.flatten_csv(source, destination)

    assert destination.read_text(encoding="utf-8") == (
        "timestamp,machine_id,important_features\n"
        '2012-01-14 00:00:00,M001,"vibration,rpm"\n'
        "2012-01-14 01:00:00,M002,pressure\n"
    )


def test_check_flat_csv_accepts_the_expected_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(publish_raw_dataset, "EXPECTED_COLUMNS", 3)
    monkeypatch.setattr(publish_raw_dataset, "EXPECTED_ROWS", 2)
    csv_path = tmp_path / "flat.csv"
    csv_path.write_text("a,b,c\n1,2,3\n4,5,6\n", encoding="utf-8")

    publish_raw_dataset.check_flat_csv(csv_path)


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("a,b\n1,2\n", "Expected 3 columns but found 2."),
        ("a,b,c\n1,2\n", "Line 2: expected 3 values but found 2."),
        ("a,b,c\n1,2,3\n", "Expected 2 rows but found 1."),
        ("", "Expected 3 columns but found 0."),
    ],
)
def test_check_flat_csv_rejects_a_wrong_shape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    contents: str,
    message: str,
) -> None:
    monkeypatch.setattr(publish_raw_dataset, "EXPECTED_COLUMNS", 3)
    monkeypatch.setattr(publish_raw_dataset, "EXPECTED_ROWS", 2)
    csv_path = tmp_path / "flat.csv"
    csv_path.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        publish_raw_dataset.check_flat_csv(csv_path)


def test_publish_commits_the_csv_and_card_then_moves_the_raw_tag(
    tmp_path: Path, fake_api: FakeApi
) -> None:
    flat_csv = tmp_path / "predictive_maintenance_data.csv"
    flat_csv.write_text("a,b\n1,2\n", encoding="utf-8")

    revision = publish_raw_dataset.publish(flat_csv)

    assert revision == "raw-commit-sha"
    assert len(fake_api.commits) == 1
    commit = fake_api.commits[0]
    assert commit["repo_id"] == publish_raw_dataset.REPO_ID
    assert commit["repo_type"] == "dataset"
    assert commit["commit_message"] == "Publish the flattened raw dataset"

    operations = commit["operations"]
    assert len(operations) == 2
    assert all(isinstance(operation, CommitOperationAdd) for operation in operations)
    assert operations[0].path_in_repo == publish_raw_dataset.RAW_PATH_IN_REPO
    assert str(operations[0].path_or_fileobj) == str(flat_csv)
    assert operations[1].path_in_repo == publish_raw_dataset.CARD_PATH_IN_REPO
    assert str(operations[1].path_or_fileobj) == str(publish_raw_dataset.CARD_PATH)

    assert fake_api.deleted_tags == [
        (publish_raw_dataset.REPO_ID, "raw", "dataset"),
    ]
    assert fake_api.created_tags == [
        (publish_raw_dataset.REPO_ID, "raw", "raw-commit-sha", "dataset"),
    ]


def test_main_stops_when_the_local_raw_file_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(publish_raw_dataset, "LOCAL_RAW_PATH", tmp_path / "missing.csv")

    assert publish_raw_dataset.main() == 1
    assert "Raw file not found" in capsys.readouterr().out
