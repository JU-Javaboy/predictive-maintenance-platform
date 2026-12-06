# C1: Sensor Quality Service

```bash
uv run --directory services/c1-sensor-quality uvicorn c1_sensor_quality.main:app --reload
```

## Operational endpoints

Interactive API documentation is available at `/docs` (Swagger UI) and
`/redoc`; the raw OpenAPI schema is served at `/openapi.json`.

- `GET /health` confirms that the process is running.
- `GET /ready` reports `ready` or `degraded`; it becomes degraded after a batch
  is rejected.
- `GET /model` reports the anomaly-detection model version and configuration
  state. The current build returns the placeholder `untrained` /
  `not_configured` until inference is wired into the HTTP API.
- `POST /quality/batches` processes a batch and returns processed records plus
  a quality summary.
- `GET /metrics` exposes C1 counters for batches, accepted/repaired/quarantined
  records, duplicates, model predictions, low-confidence predictions, and
  concept-drift warnings. Pass `?batch_id=<id>` to get the counters for the most
  recent batch with that ID (404 if unknown); model-behavior counters remain
  process-wide.

## Clean the raw dataset

The raw and cleaned datasets live on Hugging Face
(`Pierre918/predictive-maintenance-platform-dataset`); no data file is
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

The inference code is in `src/c1_sensor_quality/anomaly_detector/`. It uses:

- `models/anomaly_detector_rf.pkl` - the trained classifier;
- `src/c1_sensor_quality/imputation_params.json` - the shared per-mode medians
  (the same file the cleaning rules use);
- `src/c1_sensor_quality/anomaly_detector/constants.py` - the z-score scales,
  sensor resolutions and fleet-share lookup.

Inference never recomputes a statistic from live data.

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

`AnomalyDetector.load` looks for the model in `models/`. Override its location
with `C1_ANOMALY_MODEL_PATH` and the shared settings file with
`C1_IMPUTATION_PARAMS_PATH`.
