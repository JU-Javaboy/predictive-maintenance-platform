# Predictive Maintenance Platform

An AI-enabled predictive maintenance platform centered on an independently
deployable REST service:

- **C1** sensor quality and data validation

## Development

Install the workspace environments and development tools:

```bash
uv sync --all-packages
```

Run the test suite and lint checks:

```bash
uv run pytest
uv run ruff check .
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the branching and pull request workflow.

The C1 service has its own `pyproject.toml` and can be run independently with
the command documented in its service directory.

## Datasets

The data lives on Hugging Face, not in Git:
[ragjunior/predictive-maintenance-platform-dataset](https://huggingface.co/datasets/ragjunior/predictive-maintenance-platform-dataset).

| Config            | Tag                 | Contents                                                       |
| ----------------- | ------------------- | -------------------------------------------------------------- |
| `cleaned`         | `raw`               | `data/cleaned/predictive_maintenance_data.csv` (flattened raw) |
| `cleaned`         | `cleaned`           | `data/cleaned/predictive_maintenance_data.parquet`             |
| `anomaly-detection` | `anomaly-detection` | `data/anomaly-detection/{train,validation,test}.parquet`      |

Scripts and notebooks read a tagged revision, so the data a run used is always
reproducible; `publish_raw_dataset.py` is the one-shot upload of the local raw
file. Publish or refresh the datasets from the project root:

```bash
uv run python scripts/publish_raw_dataset.py   # local raw CSV -> raw tag (one-shot)
uv run python scripts/clean_raw_data.py        # raw tag -> cleaned tag
```

The `anomaly-detection` config is published by
`notebooks/anomaly_detection_exploration.ipynb`: with `PUBLISH = True` in its
publication cell, the notebook commits the exact frames it trains on, before
`rf.fit`, and moves the `anomaly-detection` tag.

Read the cleaned data with the `datasets` library (a development dependency):

```python
from datasets import load_dataset

df = load_dataset(
    "ragjunior/predictive-maintenance-platform-dataset",
    "cleaned",
    revision="cleaned",
    split="full",
).to_pandas()
```

The dataset card is versioned as `docs/huggingface-dataset-card.md` and uploaded
unchanged by the scripts.

## Models

The C1 anomaly model lives on Hugging Face, not in Git:
[ragjunior/maintenance-sensor-anomaly-predictor](https://huggingface.co/ragjunior/maintenance-sensor-anomaly-predictor).

| Artifact                  | Tag        | Contents                                 |
| ------------------------- | ---------- | ---------------------------------------- |
| `anomaly_detector_rf.pkl` | `champion` | scikit-learn RandomForest deployed by C1 |

The service downloads the `champion` revision at first use. Train and publish
from the project root:

```bash
# local pickle -> champion tag
uv run python scripts/publish_model.py --message "Retrain C1 detector"
```

See [docs/model-versioning.md](docs/model-versioning.md) for promotion and
rollback.

## Data split

The dataset must be split chronologically: the first two years are available
for training and validation, while the final year is reserved exclusively for
testing. Raw, processed, and model artifacts are intentionally kept outside
the service packages. The published `cleaned` split is named `full`; the
`anomaly-detection` config contains the `train`, `validation`, and `test` frames
on which the anomaly model is fitted, with their already computed features. See
[docs/data-split.md](docs/data-split.md).
