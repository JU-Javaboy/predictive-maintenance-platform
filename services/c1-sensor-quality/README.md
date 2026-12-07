# C1: Sensor Quality Service

```bash
uv run --directory services/c1-sensor-quality uvicorn c1_sensor_quality.main:app --reload
```

## API endpoints

Interactive API documentation is available at `/docs` (Swagger UI) and
`/redoc`; the raw OpenAPI schema is served at `/openapi.json`.

### Version 1 (`v1`)

All public API data shapes live in `src/c1_sensor_quality/api/v1/schemas.py`.

- `POST /v1/quality/batches` cleans a batch of sensor rows, runs anomaly
  inference on accepted and repaired records, and returns a `BatchResponse`
  (`summary` plus `records` with predicted anomaly type, confidence and
  fallback status). Submit batches chronologically so the detector's
  seven-day same-machine history stays valid: a batch that starts before the
  last accepted reading is refused with `409` and code `out_of_order_batch`,
  and is not counted in the metrics.
- `GET /v1/model` reports the deployed model: its Hugging Face repository,
  revision, the commit SHA of the loaded artifact, its scikit-learn version and
  labels. See `docs/model-versioning.md`.
- Legacy unversioned paths (`/quality/batches`, `/model`) still work for now
  so existing callers do not break, but they are marked deprecated.

### Operational endpoints

Interactive API documentation is available at `/docs` (Swagger UI) and
`/redoc`; the raw OpenAPI schema is served at `/openapi.json`.

- `GET /health` confirms that the process is running.
- `GET /ready` reports `ready` or `degraded` and verifies the model is loaded.
  It becomes degraded after a batch is rejected and recovers after the next
  healthy batch.
- `GET /metrics` exposes C1 counters for batches, accepted/repaired/quarantined
  records, duplicates, model predictions, low-confidence predictions, and
  concept-drift warnings. Pass `?batch_id=<id>` to get the counters for the most
  recent batch with that ID (404 if unknown); model-behavior counters remain
  process-wide.

### Error format

When a request fails (for example, invalid JSON, wrong field types, or an
unknown path), C1 returns one consistent JSON error shape (`ErrorResponse`):

```json
{
  "code": "validation_error",
  "message": "The request data is not valid.",
  "details": [
    {
      "field": "records.0.temperature",
      "message": "Input should be a valid number"
    }
  ]
}
```

## Docker

```bash
docker build -f services/c1-sensor-quality/Dockerfile -t c1-sensor-quality .
```

The image does not contain the model: the service downloads it from Hugging
Face on first use (see `docs/model-versioning.md`), so the container needs
network access to `huggingface.co`.

## Clean the raw dataset

The raw and cleaned datasets live on Hugging Face
(`ragjunior/predictive-maintenance-platform-dataset`); no data file is
committed to Git. Run these from the project root:

```bash
uv sync --all-packages                                # install everything
uv run python scripts/clean_raw_data.py               # clean and publish
uv run python scripts/clean_raw_data.py --no-publish  # clean and print the summary only
```

- Input: the `raw` tag of the dataset repo
  (`data/cleaned/predictive_maintenance_data.csv`).
- Output: the `cleaned` tag of the same repo
  (`data/cleaned/predictive_maintenance_data.parquet`, config `cleaned`, split
  `full`).
- The output has the 18 original columns, plus `quality_disposition` (valid or repaired)
  and `quality_flags` (what we found or changed in that row).
- The script prints a summary. If the data breaks a rule, it stops with a clear
  message and publishes nothing.
- Cleaning settings (thresholds, limits, medians) are in
  `src/c1_sensor_quality/imputation_params.json`.

## Anomaly detection

The inference code is in `src/c1_sensor_quality/anomaly_detector/`. The trained
classifier is not stored in Git: it is downloaded from Hugging Face
(`ragjunior/maintenance-sensor-anomaly-predictor`, tag `champion`) on first use.
The frozen preprocessing stays local:

- `src/c1_sensor_quality/imputation_params.json` - the shared per-mode medians
  (the same file the cleaning rules use);
- `src/c1_sensor_quality/anomaly_detector/constants.py` - the z-score scales,
  sensor resolutions and fleet-share lookup.

Inference never recomputes a statistic from live data.

| Environment variable          | Default                                             |
| ----------------------------- | --------------------------------------------------- |
| `C1_ANOMALY_MODEL_REPO`       | `ragjunior/maintenance-sensor-anomaly-predictor`    |
| `C1_ANOMALY_MODEL_REVISION`   | `champion`                                          |
| `C1_IMPUTATION_PARAMS_PATH`   | the packaged `imputation_params.json`               |

The service needs outbound access to `huggingface.co`. There is no local default
and no fallback: a failed download raises an error naming the repository,
revision and file.

Programmatically, `AnomalyDetector.load(repo_id="owner/model", revision="v2")`
overrides the environment variables.

Score a raw batch. Rows must contain `timestamp`, `machine_id`,
`operating_mode` and the five sensor columns:

```python
import pandas as pd
from c1_sensor_quality.anomaly_detector import detect_anomaly

batch = pd.read_csv("batch.csv", parse_dates=["timestamp"])
predictions = detect_anomaly(batch)  # anomaly_type + probabilities
# anomaly_type, anomaly_confidence, probability_normal,
# probability_sensor_frozen, probability_sensor_spike
```

`detect_anomaly` reuses one detector, so call it in chronological order: the
7-day same-machine repetition history is causal. Call
`get_detector().reset_history()` to start a new stream.

For the features and reporting evidence alongside the prediction, use
`AnomalyDetector.score`:

```python
from c1_sensor_quality.anomaly_detector import AnomalyDetector

detector = AnomalyDetector.load()
scored = detector.score(batch)
# prepared features/evidence + predicted_anomaly_type, predicted_confidence
```

The loaded detector exposes its provenance: `repo_id`, `revision`, `commit_sha`,
`filename`, `labels`, `n_features`, `sklearn_version` and `source`.

### Publish a new model

Train or export the pickle locally (the notebook writes
`models/anomaly_detector_rf.pkl`), then run from the project root:

```bash
uv run python scripts/publish_model.py --message "Retrain C1 detector"
```

The script validates the artifact, uploads it with the model card and moves the
`champion` tag. `--message` is required; use `--notes` to describe what
changed. See [docs/model-versioning.md](../../docs/model-versioning.md) for
promotion, rollback and tag details.
