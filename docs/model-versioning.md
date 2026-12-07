# Model versioning

Model artifacts live on Hugging Face, not in Git:

- model repo:
  [ragjunior/maintenance-sensor-anomaly-predictor](https://huggingface.co/ragjunior/maintenance-sensor-anomaly-predictor)
- C1 artifact: `anomaly_detector_rf.pkl` (pickle, scikit-learn)
- model card: `docs/huggingface-model-card.md`, published as the repo `README.md`

## Repository layout and tags

```text
main (latest commit)
├── README.md                  <- docs/huggingface-model-card.md
└── anomaly_detector_rf.pkl

tags
└── champion -> commit of the promoted model
```

- `champion` is the deployed model. The C1 service loads
  `revision="champion"` by default.
- Promotion is moving `champion` to another commit. No code change is needed.
- Rollback is moving `champion` back to the previous commit.
- A future variant is an extra tag (`variant/<name>`) pointing at its own
  commit, with the same file layout. The publishing script already takes
  `--tag`.

## How the service resolves the artifact

`AnomalyDetector.load()` downloads from the Hub on first use. There is no local
default and no fallback: if the download fails, loading fails with an error that
names the repository, the revision and the file.

| Setting                     | Default                                          |
| --------------------------- | ------------------------------------------------ |
| `C1_ANOMALY_MODEL_REPO`     | `ragjunior/maintenance-sensor-anomaly-predictor` |
| `C1_ANOMALY_MODEL_REVISION` | `champion`                                       |
| `C1_IMPUTATION_PARAMS_PATH` | the packaged `imputation_params.json`            |

The revision can be a tag or a commit SHA. The loader records the resolved
commit SHA on the detector (`commit_sha`), so a deployment can be identified
even though `champion` is mutable. If the Hub cannot report the SHA, loading
still succeeds and `commit_sha` stays `None`.

Programmatically, `AnomalyDetector.load(repo_id="owner/model", revision="v2")`
overrides both environment variables.

`C1_IMPUTATION_PARAMS_PATH` is not a model fallback: it selects the frozen
preprocessing medians, which stay in the service code.

## Publish and promote

From the project root:

```bash
uv sync --all-packages
uv run python scripts/publish_model.py \
  --message "Retrain C1 detector on the anomaly-detection commit f672bcce"
```

The script:

1. reads the local, untracked `models/anomaly_detector_rf.pkl`;
2. validates the estimator type, the labels, the feature order and the
   scikit-learn version;
3. commits the pickle and the model card;
4. moves the `champion` tag to the new commit and prints the commit SHA.

The commit subject is required: `--message` names the version, and `--notes`
optionally records what changed. The Hub commit history keeps both, so it is the
change log for model versions:

```bash
uv run python scripts/publish_model.py \
  --message "Retrain C1 detector on the anomaly-detection commit f672bcce" \
  --notes "Features unchanged. Validation macro F1 1.000; test macro F1 1.000."
```

Promote a specific tag or repository with the CLI options:

```bash
uv run python scripts/publish_model.py --tag champion --message "Retrain C1 detector"
uv run python scripts/publish_model.py --tag variant/experimental \
  --repo-id owner/repo --message "Experimental detector variant"
```

Verify a publication:

```bash
hf repos tag list ragjunior/maintenance-sensor-anomaly-predictor --type model
hf download ragjunior/maintenance-sensor-anomaly-predictor anomaly_detector_rf.pkl \
  --revision champion --dry-run
```

Promotion and rollback use the same command: run the publish script to create a
new commit and move `champion`, or move the tag directly with the Hub UI/CLI to
an older commit.

## Relationship between code, data and model versions

- Data: `ragjunior/predictive-maintenance-platform-dataset`, tags `raw`,
  `cleaned` and `anomaly-detection`.
- Model: `champion` points at the artifact trained from that dataset. The model
  card pins the dataset commit SHA in its `model-index` metadata, so the link
  stays accurate even when the dataset tag moves.
- Code: the service declares the exact scikit-learn version used to pickle the
  model (`scikit-learn==1.9.1`) and validates the feature order against
  `FEATURES`.

A model is reproducible only when the data tag, the commit SHA behind the model
tag and the service commit are all known. The model card records the training
provenance; the loader records the deployed commit SHA. The model card is
replaced at every publish, so the commit subject and `--notes` are the only
per-version record of what changed.

## Known limits

- **Pickle is code execution.** Only load artifacts from this repository, and
  prefer a pinned commit revision outside the demo.
- **Mutable `champion`.** Promotion changes the deployed model without a code
  change. The resolved SHA is the deployment's identity.
- **Runtime network dependency.** The container ships no artifact and downloads
  it at first use. It needs outbound access to `huggingface.co`.
- **No offline fallback by design.** An unreachable Hub means the detector does
  not load; the error says what to fix.
- **scikit-learn version coupling.** The artifact is pickled with 1.9.1, so the
  service pins that exact version. The loader records the artifact version and
  warns when it differs from the running interpreter.
- **Preprocessing stays in code.** A variant with different scales or features
  would need a per-variant config on the Hub and a refactor of
  `constants.py`, `features.py` and `guardrails.py`.
