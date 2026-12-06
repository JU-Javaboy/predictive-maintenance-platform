# Model versioning

C1 treats its trained model as a versioned software artefact. Each model file
has a manifest next to it that records its version, where it came from and how
it scored. The service reads that manifest at startup, checks it against the
file it actually loaded, and reports the result through the API.

## Where things live

| File | What it is |
| --- | --- |
| `models/anomaly_detector_rf.pkl` | The trained classifier that C1 loads. |
| `models/anomaly_detector_rf.json` | Its manifest: version, SHA-256 checksum, training data window, hyperparameters, features, labels and evaluation results. |
| `notebooks/anomaly_detection_exploration.ipynb` | The notebook that trains the model and writes the `.pkl` file. |
| `docs/model-versioning.md` | This file: the versioning rules and the changelog below. |

The manifest always has the same name as the model, with `.json` in place of
`.pkl`. A deployment that sets `C1_ANOMALY_MODEL_PATH` must put the matching
manifest next to that file. The Docker image copies both.

## Which version is deployed

`GET /v1/model` reports the model that is actually running:

```json
{
  "model_name": "anomaly_detector_rf",
  "model_version": "1.0.0",
  "status": "loaded",
  "artifact_verified": true,
  "artifact_sha256": "99ac8043d58c3702d717a1c11f4aea4d12eb4133ae5b11afa8a760eb44238417",
  "trained_at": "2026-11-25",
  "training_data_start": "2012-01-14T00:00:00",
  "training_data_end": "2013-07-15T00:00:00",
  "labels": ["normal", "sensor_frozen", "sensor_spike"]
}
```

The checksum is calculated from the file C1 loaded, not copied from the
manifest. When it does not match the manifest, `artifact_verified` is `false`
and `status` is `unverified`: the model still serves, but someone replaced the
file without recording a new version. When there is no manifest at all,
`model_version` is `unknown`.

## Version numbers

Versions follow `MAJOR.MINOR.PATCH`:

- **MAJOR**: the model's inputs or outputs change, so callers or the
  preprocessing must change too. Examples: a new or removed feature in
  `FEATURES`, or a new label.
- **MINOR**: the model is retrained or retuned with the same inputs and
  outputs. Examples: new training window, different hyperparameters, a
  different algorithm with the same features.
- **PATCH**: nothing about the predictions changes. Examples: re-saving the same
  model for a newer scikit-learn, or correcting the manifest.

## How to release a new model version

1. Train and save the model with the notebook.
2. Update `models/anomaly_detector_rf.json`: bump `version`, and update
   `trained_at`, `source.commit`, `training_data`, `algorithm` and
   `evaluation`. Set `artifact.sha256` to the output of
   `shasum -a 256 models/anomaly_detector_rf.pkl`.
3. Add an entry to the changelog below that says what changed and why, and how
   the evaluation results compare with the previous version.
4. Run `uv run pytest`. `test_committed_model_matches_its_manifest` fails if the
   model file and its manifest checksum disagree, so a model cannot be replaced
   without a new version reaching CI.

## Changelog

### 1.0.0 (2026-11-25)

First versioned model, added in commit `1afc3a7`.

- `RandomForestClassifier` (scikit-learn 1.9.1): 200 trees,
  `class_weight="balanced_subsample"`, `random_state=42`.
- 8 features: z-scores of the five sensors, `repeated_recently_any`,
  `operating_mode_class` and `resolution_gap_max`.
- Labels: `normal`, `sensor_frozen`, `sensor_spike`. `missing_value` rows are
  repaired by deterministic rules and are not part of training.
- Trained on 262,510 rows from 2012-01-14 to 2013-07-15 (exclusive). See
  `docs/data-split.md` for the split.
- Validation (2013-07-15 to 2014-01-14) and test (2014-01-14 to 2015-01-13)
  both reached a macro F1 score and accuracy of 1.000.

Those perfect scores come from a synthetic dataset where faults are easy to
tell apart. In the training data, for example, every frozen reading is the
literal value `5.0`. They are not an estimate of performance on real sensors,
which is why C1 also has guardrails, a conservative fallback and concept-drift
monitoring.
