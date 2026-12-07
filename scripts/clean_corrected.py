"""Cleans the 3-year raw dataset with the same rules the C1 API will use.

1. Downloads the raw CSV from Hugging Face (tag ``raw``).
2. Checks every row against the CorrectedSensorRecord schema.
3. Cleans the whole file as one batch with process_batch().
4. Keeps the valid and repaired rows in a DataFrame, with two extra columns:
   quality_disposition and quality_flags.
5. Commits the DataFrame as Parquet to the dataset repo. The same commit deletes
   the raw CSV and uploads the dataset card, then the ``cleaned`` tag is moved
   to it.

    uv run python scripts/clean_raw_data.py                # clean and publish
    uv run python scripts/clean_raw_data.py --no-publish   # clean only

If a row does not match the schema, or the batch is rejected, nothing is published.
"""

import argparse
import sys
import tempfile
from pathlib import Path

import pandas as pd
from c1_sensor_quality.parser import read_csv_rows
from c1_sensor_quality.quality import process_batch_corrected
from c1_sensor_quality.schemas import (
    BatchRequest,
    CorrectedBatchRequest,
    CorrectedProcessedRecord,
    QualityReportSummary,
    RecordDisposition,
    CorrectedSensorRecord,
)
from huggingface_hub import (
    CommitOperationAdd,
    CommitOperationDelete,
    HfApi,
    hf_hub_download,
)
from huggingface_hub.utils import RevisionNotFoundError
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CARD_PATH = PROJECT_ROOT / "docs" / "huggingface-dataset-card.md"

REPO_ID = "ragjunior/predictive-maintenance-platform-dataset"
RAW_TAG = "raw"
RAW_PATH_IN_REPO = "data/cleaned/predictive_maintenance_data.csv"
CLEANED_TAG = "cleaned"
CLEANED_PATH_IN_REPO = "data/cleaned/predictive_maintenance_data.parquet"
CARD_PATH_IN_REPO = "README.md"

OUTPUT_COLUMNS = list(CorrectedSensorRecord.model_fields)
ACCEPTED_DISPOSITIONS = {RecordDisposition.VALID, RecordDisposition.REPAIRED}
TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"


def download_raw_csv() -> Path:
    """Returns the local path of the raw CSV, downloaded from the ``raw`` tag."""
    cached_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=RAW_PATH_IN_REPO,
        repo_type="dataset",
        revision=RAW_TAG,
    )
    return Path(cached_path)


def load_batch(csv_path: Path) -> CorrectedBatchRequest:
    """Reads the raw CSV as one batch. Stops with an error if any row does not match the schema."""
    records: list[CorrectedSensorRecord] = []
    with open(csv_path, encoding="utf-8") as raw_file:
        for line_number, row in read_csv_rows(raw_file):
            try:
                records.append(CorrectedSensorRecord(**row))
            except ValidationError as error:
                raise ValueError(
                    f"Line {line_number} does not match the schema.\n{error}"
                ) from error
    return CorrectedBatchRequest(batch_id=csv_path.stem, records=records)


def build_frame(processed: list[CorrectedProcessedRecord]) -> pd.DataFrame:
    """Keeps the valid and repaired rows with their quality columns. Other rows are left out."""
    rows = []
    for item in processed:
        if item.disposition not in ACCEPTED_DISPOSITIONS:
            continue
        row = item.record.model_dump()
        row["quality_disposition"] = item.disposition.value
        row["quality_flags"] = ";".join(item.flags) or "none"
        rows.append(row)

    frame = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], format=TIMESTAMP_FORMAT)
    return frame


def print_summary(summary: QualityReportSummary) -> None:
    """Prints the summary from process_batch()."""
    print(f"Status:              {summary.status}")
    print(f"Rows received:       {summary.received:,}")
    print(f"Rows accepted:       {summary.accepted:,}")
    print(f"Rows repaired:       {summary.repaired:,}")
    print(f"Rows quarantined:    {summary.quarantined:,}")
    print(f"Duplicates excluded: {summary.duplicates_excluded:,}")
    for reason in summary.reasons[:10]:
        print(f"  - {reason}")
    if len(summary.reasons) > 10:
        print(f"  ... and {len(summary.reasons) - 10:,} more reasons")


def move_tag(api: HfApi, tag: str, revision: str) -> None:
    """Points ``tag`` at ``revision``. A tag that does not exist yet is created."""
    try:
        api.delete_tag(repo_id=REPO_ID, tag=tag, repo_type="dataset")
    except RevisionNotFoundError:
        pass
    api.create_tag(repo_id=REPO_ID, tag=tag, revision=revision, repo_type="dataset")


def publish_cleaned(parquet_path: Path) -> str:
    """Commits the Parquet file, deletes the raw CSV, and moves the ``cleaned`` tag."""
    api = HfApi()
    commit = api.create_commit(
        repo_id=REPO_ID,
        repo_type="dataset",
        operations=[
            CommitOperationAdd(
                path_in_repo=CLEANED_PATH_IN_REPO, path_or_fileobj=str(parquet_path)
            ),
            CommitOperationDelete(path_in_repo=RAW_PATH_IN_REPO),
            CommitOperationAdd(path_in_repo=CARD_PATH_IN_REPO, path_or_fileobj=str(CARD_PATH)),
        ],
        commit_message="Publish the cleaned dataset",
    )
    move_tag(api, CLEANED_TAG, commit.oid)
    return commit.oid


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean the raw dataset and publish it.")
    parser.add_argument(
        "--no-publish",
        action="store_true",
        help="Clean the data and print the summary without committing to Hugging Face.",
    )
    args = parser.parse_args(argv)

    try:
        batch = load_batch(download_raw_csv())
    except ValueError as error:
        print(f"Batch rejected. {error}")
        return 1

    processed, summary = process_batch_corrected(batch)
    print_summary(summary)

    if summary.status == "rejected":
        print("Batch rejected. Nothing published.")
        return 1

    frame = build_frame(processed)
    print(f"Rows kept:          {len(frame):,}")

    if args.no_publish:
        print("Nothing published (--no-publish).")
        return 0

    with tempfile.TemporaryDirectory() as temp_dir:
        parquet_path = Path(temp_dir) / "predictive_maintenance_data.parquet"
        frame.to_parquet(parquet_path, index=False)
        revision = publish_cleaned(parquet_path)

    print(f"Published {CLEANED_PATH_IN_REPO} and moved the '{CLEANED_TAG}' tag to {revision}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
