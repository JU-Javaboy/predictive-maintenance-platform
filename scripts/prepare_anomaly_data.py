"""Prepares the anomaly-detection dataset and publishes it to Hugging Face.

1. Loads the cleaned dataset from Hugging Face (config ``cleaned``, tag ``cleaned``).
2. Splits it chronologically with ``chronological_split``.
3. Adds the anomaly-detector features to each partition with a single shared
   ``MachineRepeatIndex``, so the 7-day same-machine history carries over from
   one partition to the next.
4. Commits the three Parquet files and the dataset card, then moves the
   ``anomaly-detection`` tag to that commit.

    uv run python scripts/prepare_anomaly_data.py

Every row of each partition is published, including ``missing_value`` rows: the
anomaly notebook filters them itself, because that choice belongs to the model.
"""

import sys
import tempfile
from pathlib import Path

import pandas as pd
from c1_sensor_quality.anomaly_detector.constants import SENSORS
from c1_sensor_quality.anomaly_detector.features import load_imputation_params, prepare_frame
from c1_sensor_quality.anomaly_detector.utils.values_repeated import MachineRepeatIndex
from c1_sensor_quality.split import chronological_split
from datasets import load_dataset
from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.utils import RevisionNotFoundError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CARD_PATH = PROJECT_ROOT / "docs" / "huggingface-dataset-card.md"

REPO_ID = "Pierre918/predictive-maintenance-platform-dataset"
CLEANED_CONFIG = "cleaned"
CLEANED_TAG = "cleaned"
ANOMALY_DETECTION_TAG = "anomaly-detection"
CARD_PATH_IN_REPO = "README.md"

SPLITS = ("train", "validation", "test")


def load_cleaned() -> pd.DataFrame:
    """Returns the cleaned dataset as a DataFrame."""
    dataset = load_dataset(REPO_ID, CLEANED_CONFIG, revision=CLEANED_TAG, split="full")
    return dataset.to_pandas()


def prepare_splits(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Splits ``frame`` chronologically and adds the anomaly features to each partition.

    The partitions are prepared in chronological order with one shared
    ``MachineRepeatIndex``: a validation or test row sees the same-machine
    history that really existed before it, exactly like in production.
    """
    imputation_params = load_imputation_params()
    repeat_index = MachineRepeatIndex(SENSORS)

    partitions = dict(zip(SPLITS, chronological_split(frame), strict=True))
    return {
        name: prepare_frame(partitions[name], imputation_params, repeat_index) for name in SPLITS
    }


def move_tag(api: HfApi, tag: str, revision: str) -> None:
    """Points ``tag`` at ``revision``. A tag that does not exist yet is created."""
    try:
        api.delete_tag(repo_id=REPO_ID, tag=tag, repo_type="dataset")
    except RevisionNotFoundError:
        pass
    api.create_tag(repo_id=REPO_ID, tag=tag, revision=revision, repo_type="dataset")


def publish(prepared: dict[str, pd.DataFrame]) -> str:
    """Commits one Parquet file per partition plus the card, and moves the tag."""
    api = HfApi()
    with tempfile.TemporaryDirectory() as temp_dir:
        operations = []
        for name in SPLITS:
            parquet_path = Path(temp_dir) / f"{name}.parquet"
            prepared[name].to_parquet(parquet_path, index=False)
            operations.append(
                CommitOperationAdd(
                    path_in_repo=f"data/anomaly-detection/{name}.parquet",
                    path_or_fileobj=str(parquet_path),
                )
            )
        operations.append(
            CommitOperationAdd(path_in_repo=CARD_PATH_IN_REPO, path_or_fileobj=str(CARD_PATH))
        )

        commit = api.create_commit(
            repo_id=REPO_ID,
            repo_type="dataset",
            operations=operations,
            commit_message="Publish the anomaly-detection dataset",
        )

    move_tag(api, ANOMALY_DETECTION_TAG, commit.oid)
    return commit.oid


def main() -> int:
    prepared = prepare_splits(load_cleaned())

    for name in SPLITS:
        part = prepared[name]
        print(
            f"{name:10s} {len(part):>7,} rows  "
            f"{part['timestamp'].min()} -> {part['timestamp'].max()}"
        )

    revision = publish(prepared)
    print(
        f"Published data/anomaly-detection and moved the '{ANOMALY_DETECTION_TAG}' tag to {revision}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
