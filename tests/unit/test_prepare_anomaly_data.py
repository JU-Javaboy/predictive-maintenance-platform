"""Tests for preparing the anomaly-detection splits and publishing them.

No network: the Hugging Face API is replaced by a fake. The split test runs the
real ``chronological_split`` and feature code on four rows, enough to prove that
one shared ``MachineRepeatIndex`` carries the 7-day history from one partition
to the next.
"""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import prepare_anomaly_data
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
                # The temp files are deleted when publish() returns, so check
                # they existed while the commit was being built.
                "files_exist": [
                    Path(operation.path_or_fileobj).is_file()
                    for operation in operations
                    if isinstance(operation, CommitOperationAdd)
                ],
            }
        )
        return SimpleNamespace(oid="anomaly-commit-sha")

    def create_tag(self, *, repo_id: str, tag: str, revision: str, repo_type: str) -> None:
        self.created_tags.append((repo_id, tag, revision, repo_type))


@pytest.fixture
def fake_api(monkeypatch: pytest.MonkeyPatch) -> FakeApi:
    api = FakeApi()
    monkeypatch.setattr(prepare_anomaly_data, "HfApi", lambda: api)
    monkeypatch.setattr(prepare_anomaly_data, "RevisionNotFoundError", TagNotFoundError)
    return api


def test_load_cleaned_reads_the_cleaned_tag_as_one_full_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    expected = pd.DataFrame({"timestamp": pd.to_datetime(["2012-01-14 00:00"])})

    class FakeDataset:
        def to_pandas(self) -> pd.DataFrame:
            return expected

    def fake_load_dataset(*args, **kwargs) -> FakeDataset:
        calls.append((args, kwargs))
        return FakeDataset()

    monkeypatch.setattr(prepare_anomaly_data, "load_dataset", fake_load_dataset)

    result = prepare_anomaly_data.load_cleaned()

    assert result is expected
    assert calls == [
        (
            (prepare_anomaly_data.REPO_ID, "cleaned"),
            {"revision": "cleaned", "split": "full"},
        )
    ]


def _boundary_frame() -> pd.DataFrame:
    """Four identical rows around the split boundaries, one hour apart."""
    timestamps = [
        "2013-07-14 23:00:00",  # last training hour
        "2013-07-15 00:00:00",  # first validation hour
        "2014-01-13 23:00:00",  # last validation hour
        "2014-01-14 00:00:00",  # first test hour
    ]
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(timestamps),
            "machine_id": ["M001"] * 4,
            "operating_mode": ["NORMAL"] * 4,
            "pressure": [97.0] * 4,
            "rpm": [1650.0] * 4,
            "temperature": [57.0] * 4,
            "vibration": [3.5] * 4,
            "power": [230.0] * 4,
        }
    )


def test_prepare_splits_reuses_one_history_across_the_partitions() -> None:
    prepared = prepare_anomaly_data.prepare_splits(_boundary_frame())

    assert set(prepared) == set(prepare_anomaly_data.SPLITS)
    assert sum(len(part) for part in prepared.values()) == 4

    train = prepared["train"]
    validation = prepared["validation"]
    test = prepared["test"]

    assert len(train) == 1
    assert len(validation) == 2
    assert len(test) == 1

    # The first training row has no past, the first validation row sees the
    # training hour that comes just before it, and the test row sees the last
    # validation hour. A per-partition index would return 0 for both.
    assert train["repeated_recently_any"].tolist() == [0]
    assert validation["repeated_recently_any"].tolist() == [1, 0]
    assert test["repeated_recently_any"].tolist() == [1]


def _tiny_partitions() -> dict[str, pd.DataFrame]:
    return {
        name: pd.DataFrame({"timestamp": pd.to_datetime(["2012-01-14 00:00"]), "value": [1]})
        for name in prepare_anomaly_data.SPLITS
    }


def test_publish_commits_each_split_and_the_card_then_moves_the_tag(
    fake_api: FakeApi,
) -> None:
    revision = prepare_anomaly_data.publish(_tiny_partitions())

    assert revision == "anomaly-commit-sha"
    assert len(fake_api.commits) == 1
    commit = fake_api.commits[0]
    assert commit["repo_id"] == prepare_anomaly_data.REPO_ID
    assert commit["repo_type"] == "dataset"
    assert commit["commit_message"] == "Publish the anomaly-detection dataset"

    operations = commit["operations"]
    assert len(operations) == 4
    assert all(isinstance(operation, CommitOperationAdd) for operation in operations)
    assert [operation.path_in_repo for operation in operations] == [
        "data/anomaly-detection/train.parquet",
        "data/anomaly-detection/validation.parquet",
        "data/anomaly-detection/test.parquet",
        prepare_anomaly_data.CARD_PATH_IN_REPO,
    ]
    assert str(operations[-1].path_or_fileobj) == str(prepare_anomaly_data.CARD_PATH)
    assert commit["files_exist"] == [True, True, True, True]

    assert fake_api.deleted_tags == [
        (prepare_anomaly_data.REPO_ID, "anomaly-detection", "dataset"),
    ]
    assert fake_api.created_tags == [
        (
            prepare_anomaly_data.REPO_ID,
            "anomaly-detection",
            "anomaly-commit-sha",
            "dataset",
        ),
    ]
