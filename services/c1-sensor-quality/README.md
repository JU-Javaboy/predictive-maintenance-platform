# C1: Sensor Quality Service

```bash
uv run --directory services/c1-sensor-quality uvicorn c1_sensor_quality.main:app --reload
```

Planned endpoints include data validation, quality reports, and model
information.

## API endpoints

### Version 1 (`v1`)

All public API data shapes live in `src/c1_sensor_quality/api/v1/schemas.py`.

- `POST /v1/quality/batches` cleans a batch of sensor rows, runs anomaly
  inference on accepted and repaired records, and returns a `BatchResponse`
  (`summary` plus `records` with predicted anomaly type, confidence and
  fallback status). Submit batches chronologically so the detector's
  seven-day same-machine history stays valid: a batch that starts before the
  last accepted reading is refused with `409` and code `out_of_order_batch`,
  and is not counted in the metrics.
- `GET /v1/model` reports the deployed model: name, version, training data
  window, the checksum of the loaded file and whether it matches the model's
  manifest. See `docs/model-versioning.md`.
- Legacy unversioned paths (`/quality/batches`, `/model`) still work for now
  so existing callers do not break, but they are marked deprecated.

### Operational endpoints

- `GET /health` confirms that the process is running.
- `GET /ready` reports `ready` or `degraded` and verifies the model is loaded.
  It becomes degraded after a batch is rejected and recovers after the next
  healthy batch.
- `GET /metrics` exposes C1 counters for batches, accepted/repaired/quarantined
  records, duplicates, model predictions, low-confidence predictions, and
  concept-drift warnings.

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

The Docker image includes the trained model. Build it from the repository root:

```bash
docker build -f services/c1-sensor-quality/Dockerfile -t c1-sensor-quality .
```

## Clean the raw dataset

Run these from the project root:

```bash
git lfs pull                                  # get the raw CSV (stored with Git LFS)
uv sync --all-packages                        # install everything
uv run python scripts/clean_raw_data.py       # clean the data
```

- Input: `data/raw/predictive_maintenance_data.csv`
- Output: `data/processed/cleaned_predictive_maintenance_data.csv`
- The output has the 18 original columns, plus `quality_disposition` (valid or repaired)
  and `quality_flags` (what we found or changed in that row).
- The script prints a summary. If the data breaks a rule, it stops with a clear
  message and saves no file.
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
