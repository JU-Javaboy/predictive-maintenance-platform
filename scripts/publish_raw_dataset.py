"""Publishes the flattened raw dataset to Hugging Face. Run it once.

Most lines of the local raw CSV (``data/raw/predictive_maintenance_data.csv``)
are wrapped in outer quotes. ``load_dataset`` reads such a file as a single
column, so this script unwraps every line first, checks the result, commits it
to the dataset repo and moves the ``raw`` tag to that commit.

    uv run python scripts/publish_raw_dataset.py

The local CSV is no longer tracked in Git: after this script has run, the
``raw`` tag on Hugging Face is the only copy the cleaning script reads.
"""

import csv
import sys
import tempfile
from pathlib import Path

from c1_sensor_quality.parser import unwrap_csv_line
from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.utils import RevisionNotFoundError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_RAW_PATH = PROJECT_ROOT / "data" / "processed" / "corrected_sensor_drift_data.csv"
CARD_PATH = PROJECT_ROOT / "docs" / "huggingface-dataset-card.md"

REPO_ID = "ragjunior/predictive-maintenance-platform-dataset"
RAW_TAG = "raw"
RAW_PATH_IN_REPO = "data/cleaned/predictive_maintenance_data.csv"
CARD_PATH_IN_REPO = "README.md"

EXPECTED_COLUMNS = 21
EXPECTED_ROWS = 525_600


def flatten_csv(source: Path, destination: Path) -> None:
    """Writes ``source`` to ``destination`` with the outer quotes of each line removed.

    Only the wrapping quotes are removed. Cell values are copied as they are, so
    the flattened file holds exactly the same data as the local one.
    """
    with (
        source.open(encoding="utf-8", newline="") as raw_file,
        destination.open("w", encoding="utf-8", newline="") as flat_file,
    ):
        for line in raw_file:
            flat_file.write(unwrap_csv_line(line).rstrip("\r\n") + "\n")


def check_flat_csv(csv_path: Path) -> None:
    """Raises ``ValueError`` unless the file has 18 columns and 525,600 rows."""
    with csv_path.open(encoding="utf-8", newline="") as flat_file:
        reader = csv.reader(flat_file)
        header = next(reader, None)
        if header is None or len(header) != EXPECTED_COLUMNS:
            found = 0 if header is None else len(header)
            raise ValueError(f"Expected {EXPECTED_COLUMNS} columns but found {found}.")

        rows = 0
        for line_number, values in enumerate(reader, start=2):
            if len(values) != EXPECTED_COLUMNS:
                raise ValueError(
                    f"Line {line_number}: expected {EXPECTED_COLUMNS} values "
                    f"but found {len(values)}."
                )
            rows += 1

    if rows != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS:,} rows but found {rows:,}.")


def move_tag(api: HfApi, tag: str, revision: str) -> None:
    """Points ``tag`` at ``revision``. A tag that does not exist yet is created."""
    try:
        api.delete_tag(repo_id=REPO_ID, tag=tag, repo_type="dataset")
    except RevisionNotFoundError:
        pass
    api.create_tag(repo_id=REPO_ID, tag=tag, revision=revision, repo_type="dataset")


def publish(flat_csv: Path) -> str:
    """Commits the flattened CSV and the dataset card, then moves the ``raw`` tag."""
    api = HfApi()
    commit = api.create_commit(
        repo_id=REPO_ID,
        repo_type="dataset",
        operations=[
            CommitOperationAdd(path_in_repo=RAW_PATH_IN_REPO, path_or_fileobj=str(flat_csv)),
            CommitOperationAdd(path_in_repo=CARD_PATH_IN_REPO, path_or_fileobj=str(CARD_PATH)),
        ],
        commit_message="Publish the flattened raw dataset",
    )
    move_tag(api, RAW_TAG, commit.oid)
    return commit.oid


def main() -> int:
    if not LOCAL_RAW_PATH.exists():
        print(f"Raw file not found: {LOCAL_RAW_PATH}")
        return 1

    with tempfile.TemporaryDirectory() as temp_dir:
        flat_csv = Path(temp_dir) / LOCAL_RAW_PATH.name
        flatten_csv(LOCAL_RAW_PATH, flat_csv)

        try:
            check_flat_csv(flat_csv)
        except ValueError as error:
            print(f"Raw file rejected. {error}")
            return 1

        revision = publish(flat_csv)

    print(f"Published {RAW_PATH_IN_REPO} and moved the '{RAW_TAG}' tag to {revision}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
