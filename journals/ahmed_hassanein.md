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
- **Sprint Review 2 PR:** scheduled to open automatically from `dev` into
  `main` at 20:00 on 7 December.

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
