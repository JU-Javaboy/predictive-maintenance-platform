---
license: apache-2.0
library_name: scikit-learn
pipeline_tag: tabular-classification
datasets:
  - ragjunior/predictive-maintenance-platform-dataset
metrics:
  - accuracy
  - precision
  - recall
  - f1
model-index:
  - name: C1 sensor anomaly detector
    results:
      - task:
          type: tabular-classification
          name: Tabular anomaly detection
        dataset:
          type: ragjunior/predictive-maintenance-platform-dataset
          name: Predictive maintenance dataset (anomaly-detection, validation)
          config: anomaly-detection
          split: validation
          revision: f672bccea9ee79b777f2ee99f07f4a1e15e51e41
        metrics:
          - type: accuracy
            name: Validation accuracy
            value: 1.0
          - type: precision
            name: Macro precision
            value: 1.0
          - type: recall
            name: Macro recall
            value: 1.0
          - type: f1
            name: Macro F1
            value: 1.0
      - task:
          type: tabular-classification
          name: Tabular anomaly detection
        dataset:
          type: ragjunior/predictive-maintenance-platform-dataset
          name: Predictive maintenance dataset (anomaly-detection, test)
          config: anomaly-detection
          split: test
          revision: f672bccea9ee79b777f2ee99f07f4a1e15e51e41
        metrics:
          - type: accuracy
            name: Test accuracy
            value: 1.0
          - type: precision
            name: Macro precision
            value: 1.0
          - type: recall
            name: Macro recall
            value: 1.0
          - type: f1
            name: Macro F1
            value: 1.0
tags:
  - predictive-maintenance
  - anomaly-detection
  - sensor-quality
  - random-forest
---

# C1 sensor anomaly detector

Random-forest classifier used by the C1 sensor-quality service to label one
sensor reading as `normal`, `sensor_frozen` or `sensor_spike`.

The service loads this repository at runtime. The promoted model is the commit
pointed to by the `champion` tag; no artifact is baked into the container image.

## What it predicts

Exactly one label per input row:

| Label           | Meaning                                                          |
| --------------- | ---------------------------------------------------------------- |
| `normal`        | Reading is within its expected mode-specific range and resolution |
| `sensor_frozen` | Sensor stopped moving and repeats an implausible stale value      |
| `sensor_spike`  | Reading left its expected mode-specific range                     |

## Input contract

A raw batch must contain these columns:

`timestamp`, `machine_id`, `operating_mode`, `pressure`, `rpm`, `temperature`,
`vibration`, `power`.

The classifier itself consumes eight features, in this exact order:

```text
z_score_pressure
z_score_rpm
z_score_temperature
z_score_vibration
z_score_power
repeated_recently_any
operating_mode_class
resolution_gap_max
```

- `z_score_<sensor>` is `(raw - mode median) / mode scale`, where the median
  comes from the frozen `imputation_params.json` and the scale from
  `constants.py`.
- `repeated_recently_any` is 1 when any sensor of the same machine already
  emitted the exact same value during the previous 7 days. The history is
  causal: it never looks at future rows or other machines.
- `operating_mode_class` is the integer encoding of `NORMAL`, `HIGH_LOAD`,
  `IDLE`, `OVERLOAD`.
- `resolution_gap_max` is the largest per-sensor loss of decimal precision,
  normalised by that sensor's usual resolution.

## Frozen preprocessing (lives in the service code, not in this repo)

- Per-mode sensor medians: `services/c1-sensor-quality/src/c1_sensor_quality/imputation_params.json`.
- Z-score scales: `MODE_SENSOR_SCALES` in `anomaly_detector/constants.py`.
- Guardrail z-score bands and sensor resolutions: `ZSCORE_BANDS` and
  `RESOLUTION_BASELINE` in the same module.
- Seven-day same-machine repetition window: `REPEAT_WINDOW`.

A variant with different preprocessing would need its own configuration on the
Hub and a code change; this repository holds the pickle alone.

## Training provenance

- Dataset: `ragjunior/predictive-maintenance-platform-dataset`, config
  `anomaly-detection`, pinned at commit
  [`f672bcce`](https://huggingface.co/datasets/ragjunior/predictive-maintenance-platform-dataset/tree/f672bccea9ee79b777f2ee99f07f4a1e15e51e41)
  (tag `anomaly-detection`, [viewer](https://huggingface.co/datasets/ragjunior/predictive-maintenance-platform-dataset/viewer/anomaly-detection)).
- Split: chronological, half-open intervals:
  - train: 2012-01-14 00:00 → 2013-07-15 00:00
  - validation: 2013-07-15 00:00 → 2014-01-14 00:00
  - test: 2014-01-14 00:00 → 2015-01-13 00:00
- Rows labelled `missing_value` are excluded: C1 repairs them with deterministic
  rules instead of learning them.
- Estimator:
  `RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample", random_state=42)`.
- scikit-learn version used to fit and pickle: 1.9.1.

The splits are published by `notebooks/anomaly_detection_exploration.ipynb`. To
load exactly the data used for the evaluation:

```python
from datasets import load_dataset

dataset = load_dataset(
    "ragjunior/predictive-maintenance-platform-dataset",
    "anomaly-detection",
    revision="f672bccea9ee79b777f2ee99f07f4a1e15e51e41",
)
```

## Metrics

From `notebooks/anomaly_detection_exploration.ipynb`:

| Partition  | Rows    | normal | sensor_frozen | sensor_spike | Macro precision | Macro recall |
| ---------- | ------- | ------ | ------------- | ------------ | --------------- | ------------ |
| validation | 87,669  | 87,316 | 190           | 163          | 1.000           | 1.000        |
| test       | 174,345 | 173,643 | 356          | 346          | 1.000           | 1.000        |

Caveats, stated plainly:

- The test year is only evaluated, never tuned on.
- The synthetic generator makes the frozen signal trivially separable: frozen
  values are literal `5.0`, while normal readings expose many more decimals.
  Perfect scores here do not prove performance on real sensors.
- `class_weight="balanced_subsample"` favours recall for the rare classes at the
  expense of calibrated probabilities. Treat `anomaly_confidence` as a ranking,
  not as a true probability.

## Guardrails

The service does not blindly trust the model. Predictions whose confidence is at
or below 0.5 are offered to deterministic rules:

- a reading with fewer than 2 decimals is labelled `sensor_frozen`;
- a reading whose z-score leaves its sensor band is labelled `sensor_spike`.

When a rule fires, the rule's verdict replaces the model's. A low-confidence row
that no rule recognises keeps the model's prediction.

## How to load it

The C1 service downloads the artifact itself:

```bash
uv run python -c "from c1_sensor_quality.anomaly_detector import AnomalyDetector; print(AnomalyDetector.load().repo_id)"
```

Defaults: repository `ragjunior/maintenance-sensor-anomaly-predictor`, revision
`champion`, file `anomaly_detector_rf.pkl`. Override the repository or revision
with `C1_ANOMALY_MODEL_REPO` and `C1_ANOMALY_MODEL_REVISION`.

Or from Python directly:

```python
from huggingface_hub import hf_hub_download

path = hf_hub_download(
    repo_id="ragjunior/maintenance-sensor-anomaly-predictor",
    filename="anomaly_detector_rf.pkl",
    revision="champion",
)
```

## Security

The artifact is a Python pickle: loading it runs arbitrary code. Only load it
from this repository, and prefer a pinned commit revision in production instead
of the mutable `champion` tag.
