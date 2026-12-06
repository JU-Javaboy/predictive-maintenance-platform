"""Tests for cleaning the raw Hugging Face dataset and publishing the Parquet file.

No network: the download and the Hugging Face API are replaced by fakes, so the
tests pin the kept rows, the timestamp type and the commit/tag operations.
"""

from pathlib import Path
from types import SimpleNamespace

import clean_raw_data
import pandas as pd
import pytest
from c1_sensor_quality.schemas import (
    BatchRequest,
    ProcessedRecord,
    QualityReportSummary,
    RecordDisposition,
    SensorRecord,
)
from huggingface_hub import CommitOperationAdd, CommitOperationDelete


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
        return SimpleNamespace(oid="cleaned-commit-sha")

    def create_tag(self, *, repo_id: str, tag: str, revision: str, repo_type: str) -> None:
        self.created_tags.append((repo_id, tag, revision, repo_type))


@pytest.fixture
def fake_api(monkeypatch: pytest.MonkeyPatch) -> FakeApi:
    api = FakeApi()
    monkeypatch.setattr(clean_raw_data, "HfApi", lambda: api)
    monkeypatch.setattr(clean_raw_data, "RevisionNotFoundError", TagNotFoundError)
    return api


def make_record(**overrides) -> SensorRecord:
    """Makes a valid row with all 18 columns. Pass any column to change its value."""
    data = {
        "timestamp": "2012-01-14 00:00:00",
        "machine_id": "M001",
        "operating_mode": "NORMAL",
        "temperature": 57.0,
        "vibration": 3.5,
        "pressure": 97.0,
        "rpm": 1650.0,
        "power": 230.0,
        "anomaly": False,
        "anomaly_type": None,
        "failure_probability_gt": 0.05,
        "failure_in_7_days": False,
        "remaining_useful_life_hours": 750.0,
        "failure_type": "cooling_failure",
        "important_features": "temperature",
        "maintenance_action": "repair_cooling_system",
        "priority": "low",
        "concept_drift_active": False,
    }
    data.update(overrides)
    return SensorRecord(**data)


def processed(
    disposition: RecordDisposition, flags: list[str] | None = None, **overrides
) -> ProcessedRecord:
    return ProcessedRecord(
        record=make_record(**overrides),
        disposition=disposition,
        flags=flags or [],
    )


def test_download_raw_csv_reads_the_raw_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = tmp_path / "predictive_maintenance_data.csv"
    csv_path.write_text("content", encoding="utf-8")
    calls = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        return str(csv_path)

    monkeypatch.setattr(clean_raw_data, "hf_hub_download", fake_download)

    assert clean_raw_data.download_raw_csv() == csv_path
    assert calls == [
        {
            "repo_id": clean_raw_data.REPO_ID,
            "filename": clean_raw_data.RAW_PATH_IN_REPO,
            "repo_type": "dataset",
            "revision": "raw",
        }
    ]


def test_build_frame_keeps_valid_and_repaired_rows_only() -> None:
    rows = [
        processed(RecordDisposition.VALID),
        processed(RecordDisposition.REPAIRED, flags=["filled_missing_temperature"]),
        processed(RecordDisposition.QUARANTINED, flags=["hard_bounds_violated"]),
    ]

    frame = clean_raw_data.build_frame(rows)

    assert len(frame) == 2
    assert list(frame.columns) == clean_raw_data.OUTPUT_COLUMNS
    assert pd.api.types.is_datetime64_any_dtype(frame["timestamp"])
    assert frame["quality_disposition"].tolist() == ["valid", "repaired"]
    assert frame["quality_flags"].tolist() == ["none", "filled_missing_temperature"]


def test_build_frame_joins_several_flags_with_a_semicolon() -> None:
    rows = [
        processed(
            RecordDisposition.VALID,
            flags=["suspect_sensor_spike", "failure_probability_clipped"],
        )
    ]

    frame = clean_raw_data.build_frame(rows)

    assert frame.loc[0, "quality_flags"] == "suspect_sensor_spike;failure_probability_clipped"


def test_publish_cleaned_commits_the_parquet_deletes_the_csv_and_moves_the_tag(
    tmp_path: Path, fake_api: FakeApi
) -> None:
    parquet_path = tmp_path / "predictive_maintenance_data.parquet"
    parquet_path.write_bytes(b"parquet")

    revision = clean_raw_data.publish_cleaned(parquet_path)

    assert revision == "cleaned-commit-sha"
    assert len(fake_api.commits) == 1
    commit = fake_api.commits[0]
    assert commit["repo_id"] == clean_raw_data.REPO_ID
    assert commit["repo_type"] == "dataset"
    assert commit["commit_message"] == "Publish the cleaned dataset"

    added, deleted, card = commit["operations"]
    assert isinstance(added, CommitOperationAdd)
    assert added.path_in_repo == clean_raw_data.CLEANED_PATH_IN_REPO
    assert str(added.path_or_fileobj) == str(parquet_path)
    assert isinstance(deleted, CommitOperationDelete)
    assert deleted.path_in_repo == clean_raw_data.RAW_PATH_IN_REPO
    assert isinstance(card, CommitOperationAdd)
    assert card.path_in_repo == clean_raw_data.CARD_PATH_IN_REPO
    assert str(card.path_or_fileobj) == str(clean_raw_data.CARD_PATH)

    assert fake_api.deleted_tags == [
        (clean_raw_data.REPO_ID, "cleaned", "dataset"),
    ]
    assert fake_api.created_tags == [
        (clean_raw_data.REPO_ID, "cleaned", "cleaned-commit-sha", "dataset"),
    ]


def test_main_with_no_publish_cleans_without_committing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    summary = QualityReportSummary(
        batch_id="predictive_maintenance_data",
        received=2,
        accepted=2,
        repaired=1,
        quarantined=0,
        duplicates_excluded=0,
    )
    processed_rows = [
        processed(RecordDisposition.VALID),
        processed(RecordDisposition.REPAIRED, flags=["filled_missing_temperature"]),
    ]

    monkeypatch.setattr(clean_raw_data, "download_raw_csv", lambda: Path("/fake.csv"))
    monkeypatch.setattr(
        clean_raw_data, "load_batch", lambda path: BatchRequest(batch_id="x", records=[])
    )
    monkeypatch.setattr(clean_raw_data, "process_batch", lambda batch: (processed_rows, summary))
    monkeypatch.setattr(
        clean_raw_data,
        "publish_cleaned",
        lambda path: pytest.fail("--no-publish must not commit"),
    )

    assert clean_raw_data.main(["--no-publish"]) == 0
    output = capsys.readouterr().out
    assert "Rows kept:          2" in output
    assert "Nothing published (--no-publish)." in output


def test_main_publishes_when_no_publish_is_not_given(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    summary = QualityReportSummary(
        batch_id="predictive_maintenance_data",
        received=1,
        accepted=1,
        repaired=0,
        quarantined=0,
        duplicates_excluded=0,
    )
    published_paths = []

    monkeypatch.setattr(clean_raw_data, "download_raw_csv", lambda: Path("/fake.csv"))
    monkeypatch.setattr(
        clean_raw_data, "load_batch", lambda path: BatchRequest(batch_id="x", records=[])
    )
    monkeypatch.setattr(
        clean_raw_data,
        "process_batch",
        lambda batch: ([processed(RecordDisposition.VALID)], summary),
    )

    def fake_publish(path: Path) -> str:
        published_paths.append(path)
        assert path.is_file()
        return "cleaned-commit-sha"

    monkeypatch.setattr(clean_raw_data, "publish_cleaned", fake_publish)

    assert clean_raw_data.main([]) == 0
    assert len(published_paths) == 1
    assert "moved the 'cleaned' tag to cleaned-commit-sha" in capsys.readouterr().out
