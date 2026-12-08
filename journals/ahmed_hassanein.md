# Ahmed Hassanein — Project Journal

## Week of 16 November 2026

**Goal:** make C1 observable, safe when the model is unsure, and tested in CI.

- **GitHub setup:** set the default branch and organised work into `main`, `dev`
  and feature branches.
- **Planning:** reviewed open issues and took #19, #20 and #21.
- **Monitoring (#19):**
  - Added the `/health`, `/ready`, `/metrics` and `/quality/batches` endpoints.
  - Added counters for batches, records (accepted, repaired, quarantined),
    duplicates, low-confidence predictions and drift warnings.
- **Concept drift and fallback (#20):**
  - When drift, an unusual value or low confidence is detected, the record is
    marked `degraded` and a safe fallback is used.
  - Every record now says its model status, fallback and warnings.
- **Integration and Docker tests (#21):**
  - Added a test that sends data through the whole API.
  - CI now builds the Docker image and checks that `/health` responds.
- **Result:** 39 tests passing, lint and formatting clean. Ran the Docker image
  locally (Colima) and checked `/health` and `/ready`.
- Opened PR #25 into `dev` for team review.

## Week of 23 November 2026

**Goal:** finish Sprint 1 and connect the trained model to the API.

- PR #25 was reviewed and merged into `dev`.
- Opened the **Sprint Review 1** PR (#26) from `dev` into `main`.
- **Model in the API:** the batch endpoint now runs the anomaly model on clean
  and repaired rows and returns the predicted type and confidence.
- **Safer fallback:** when the model is unsure, C1 hides the model's label
  instead of changing the original data.
- **Demo script:** wrote `scripts/demo.py`, which sends real readings with
  injected faults to C1 and shows the cleaning results, the predictions against
  ground truth, a rejected batch and the metrics.

## Week of 30 November 2026

**Goal:** get the team's code working together for Sprint Review 2.

- **Fixed broken CI:** `dev` was failing lint after PR #31. Opened issue #40 and
  fixed it in PR #42 (merged).
- **Synced `dev` with `main`:** two PRs (#32 versioned API, #34 API tests) had
  gone straight to `main`. Merged them into my branch and combined them with
  the model predictions.
- **Checked our API against the project requirements:**
  - Done: versioned URLs (`/v1`), batch input, model information, one error
    format.
  - Missing: `GET` quality report (#17) and sending clean data to C2.
- **Demo updated** to use the `/v1` URLs.
- **Found a bug:** sending a batch out of time order crashed the API with a 500
  error. Opened issue #43 and fixed it in PR #45: C1 now answers with a clear
  `409` error and does not count the batch.
- **Team coordination:** created issues for Sprint Review 2 and asked the team
  to review PRs #41, #42 and #45.

## Week of 7 December 2026

**Goal:** merge everything for Sprint Review 2.

- **Resolved merge conflicts** between my PRs and two new PRs from Pierre:
  - #44: model and data now live on Hugging Face. I switched C1 to this, so
    `/v1/model` shows the exact model version (commit SHA) that is running.
  - #47: API documentation and per-batch metrics. Kept all of it and moved it
    onto the `/v1` URLs.
- **Tests run offline:** they use a small local model, so CI never depends on
  Hugging Face. 142 tests pass, and they also pass with the real model.
- **Demo fixed** for the new setup: it downloads the data from Hugging Face.
- **Sprint Review 2 PR:** opened from `dev` into `main` (#50); CI green and
  merged.
- **Prepared the slides:**
  - Slide 6 (Deployment, mine) and slide 9 (Integration, mine): checked every
    claim against the code and rewrote the speaker notes. Two bullets on
    slide 6 claimed more than the code did (model loaded "at start", image
    "pinned in uv.lock"), so I corrected them.
  - Slide 8 (Model versioning, Pierre): removed an outdated TODO (`/v1/model`
    already shows the Hugging Face commit) and wrote the speaker notes.
- **Contract with C2:** C2 shared its OpenAPI spec. Compared it with ours and
  found mismatches: `machine_id` is `"M005"` for us and `5` for C2,
  operating modes are `HIGH_LOAD` for us and `"high load"` for C2, and our
  anomaly label has a different name. Decided C1 converts before sending, so
  C2 does not change. Sent our answers and three open questions to C2: our
  `OVERLOAD` mode is not in their schema, what to do with fewer than 30 rows,
  and their Docker service name.
- **C2 answered everything:**
  - C2 now accepts all 4 operating modes, including `OVERLOAD`, in our format
    too, so we do not need to convert modes.
  - Chunks with fewer than 30 rows are still sent: C2 accepts 1 to 50 readings.
  - Inside docker compose, C1 calls `http://c2-failure-prediction:8000`.
  - C2 confirmed our plan for timeout, retry and marking a batch as "not
    forwarded". Their 422 errors use FastAPI's default `{"detail": [...]}`
    format, so our client must read that format as well as ours.
  - The contract is now agreed. Building the C2 client is the next step.
- **Reproducible Docker image (PR #51):** CI installed from `uv.lock`, but the
  image installed from `pyproject.toml`, where only scikit-learn is pinned.
  The image now runs `uv sync --locked` from the repository root, and a root
  `.dockerignore` keeps `.venv` and data out. Checked that the image has the
  same versions as `uv.lock` and passes the smoke test; CI green, waiting for
  review.
- **Prepared the live demo (8 December):**
  - Ran `scripts/demo.py` end to end against the current `champion` model.
    The numbers match the slides: 198 accepted, 1 repaired, 5 quarantined,
    1 duplicate, and 195 of 196 predictions agree with the true labels.
  - Wrote down why the demo can run only once per service start. The model
    remembers the last 7 days of readings for each machine, so batches must
    arrive in time order. The demo always sends the same day, so a second run
    gets a `409`. Restarting the service clears the memory.
- **New slides:**
  - "Live Demo" (slide 5): the four demo steps with real results, and notes on
    how to run it and what to do if it fails.
  - "Contract with C2" (slide 12, backup for questions): how our fields map to
    C2's fields, and C2's answers.
  - Updated the Integration slide with C2's answers.

## What I would present

1. **Monitoring:** `/metrics` and `/ready` show how C1 is doing at any moment.
2. **Safety:** when the model is unsure or data drifts, C1 falls back safely
   instead of guessing.
3. **Model in the API:** every clean row gets a prediction and a confidence.
4. **Traceability:** `/v1/model` shows exactly which model is deployed.
5. **Robustness:** bad requests get clear errors (`409`, `422`) instead of
   crashes.
6. **Quality:** CI checks lint, formatting, 142 tests and the Docker image on
   every PR.
7. **Reproducibility:** CI and the Docker image install the same locked
   versions from `uv.lock`.
8. **Integration:** C1's side is ready, the contract with C2 is agreed, and the
   C2 client with timeout, retry and fallback is the next step.
