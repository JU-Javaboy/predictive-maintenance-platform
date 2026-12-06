"""FastAPI application for the C1 sensor-quality service.

The module exposes the batch-cleaning pipeline over HTTP and defines the
OpenAPI metadata rendered by the interactive Swagger UI at ``/docs``.
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import PlainTextResponse

from c1_sensor_quality.anomaly_detector import detect_anomaly, get_detector
from c1_sensor_quality.fallback import apply_conservative_fallback, evaluate_model_behavior
from c1_sensor_quality.monitoring import monitoring
from c1_sensor_quality.quality import process_batch
from c1_sensor_quality.schemas import (
    BatchRequest,
    BatchResponse,
    HealthResponse,
    ModelInformationResponse,
    ReadinessResponse,
    ValidationErrorResponse,
)

API_DESCRIPTION = """
C1 is the data-quality stage of the predictive-maintenance pipeline. It receives
raw sensor batches, applies deterministic cleaning rules, and returns every
record with a disposition plus an aggregate quality report for C2.

### Processing overview

1. **Schema validation:** unknown fields, wrong types, `NaN`, and `Infinity`
   are rejected with HTTP 422 before any cleaning runs.
2. **Batch-level missing-data tiers:** below 5% missing rows, values are imputed
   with the median for the operating mode; between 5% and 10%, the affected
   rows are dropped; above 10%, the whole batch is rejected. Batches smaller
   than 100 rows are never rejected as a whole: their affected rows are imputed
   below 5% and dropped otherwise.
3. **Per-record checks:** timestamps must be real, `YYYY-MM-DD HH:MM:SS`, and
   not in the future; machine IDs must match `M###`; operating modes are
   normalized to uppercase; physical-limit violations are quarantined; suspect
   spikes are kept with a flag.
4. **Duplicate handling:** exact copies are excluded; conflicting rows with the
   same machine ID and timestamp are both quarantined.
5. **Model guardrails:** concept drift, out-of-distribution values, and
   low-confidence probabilities mark a record as `degraded` and apply a
   conservative fallback.

### Important behavior

- `POST /quality/batches` returns **HTTP 200 for every syntactically valid
  request**, including batches whose `summary.status` is `rejected`. Inspect
  the summary to determine the outcome; HTTP 422 is reserved for malformed
  request bodies.
- The API is **stateless**: batches and reports are not persisted between
  requests, and metrics reset when the process restarts.
- `GET /metrics?batch_id=...` returns the in-memory counters for the most recent
  batch with that ID. Batch counters are retained until the process restarts.
- `GET /model` currently reports a placeholder model state. The trained
  anomaly detector is available as an offline Python module but is not invoked
  by the HTTP endpoint yet.
"""

TAGS_METADATA = [
    {
        "name": "quality",
        "description": (
            "Batch ingestion, row-level validation and cleaning, and quality reporting."
        ),
    },
    {
        "name": "operations",
        "description": (
            "Liveness, readiness, model metadata, and Prometheus metrics for "
            "monitoring and orchestration."
        ),
    },
]

app = FastAPI(
    title="Sensor Quality Service",
    summary="Validate, clean, and report on batches of industrial sensor data.",
    description=API_DESCRIPTION,
    version="0.1.0",
    openapi_tags=TAGS_METADATA,
)

PREDICTION_COLUMNS = (
    "timestamp",
    "machine_id",
    "operating_mode",
    "pressure",
    "rpm",
    "temperature",
    "vibration",
    "power",
)


def _add_model_predictions(processed: list[ProcessedRecord]) -> None:
    eligible_positions = [
        position
        for position, item in enumerate(processed)
        if item.disposition in (RecordDisposition.VALID, RecordDisposition.REPAIRED)
    ]
    if not eligible_positions:
        return

    frame = pd.DataFrame(
        [
            {column: getattr(processed[position].record, column) for column in PREDICTION_COLUMNS}
            for position in eligible_positions
        ],
        index=eligible_positions,
    ).sort_values("timestamp", kind="stable")
    predictions = detect_anomaly(frame)

    low_confidence = 0
    concept_drift_detected = 0
    for position, prediction in predictions.iterrows():
        item = processed[int(position)]
        confidence = float(prediction["anomaly_confidence"])
        behavior = evaluate_model_behavior(item.record, anomaly_confidence=confidence)
        item.predicted_anomaly_type = apply_conservative_fallback(
            str(prediction["anomaly_type"]),
            behavior,
        )
        item.anomaly_confidence = confidence
        item.model_status = behavior.status
        item.fallback = behavior.fallback
        item.model_warnings = behavior.warnings
        low_confidence += int(behavior.low_confidence)
        concept_drift_detected += int(behavior.concept_drift)

    monitoring.record_model_behavior(
        predictions=len(predictions),
        low_confidence=low_confidence,
        concept_drift_detected=concept_drift_detected,
    )


@app.get(
    "/health",
    tags=["operations"],
    summary="Liveness probe",
    response_model=HealthResponse,
    responses={
        200: {"description": "The process is running and able to serve requests."},
        500: {"description": "Unexpected server error."},
    },
)
def health() -> HealthResponse:
    """Return the service liveness status.

    This endpoint confirms only that the ASGI process is up. It performs no
    dependency, model, or data-quality checks. Use `GET /ready` for readiness
    and `GET /metrics` for operational counters.

    **Errors**

    There are no endpoint-specific 4xx errors. If the process is unavailable,
    the connection fails; an unexpected server error returns HTTP 500.
    """
    return HealthResponse()


@app.get(
    "/ready",
    tags=["operations"],
    summary="Readiness probe",
    response_model=ReadinessResponse,
    responses={
        200: {"description": "Readiness state and the number of batches processed since startup."},
        500: {"description": "Unexpected server error."},
    },
)
def readiness() -> ReadinessResponse:
    """Report whether the service is ready to accept traffic.

    The service reports `degraded` after at least one batch has been rejected
    since process start, because a rejected batch signals a data-quality
    problem. The state is held in memory and resets when the process restarts;
    it stays `degraded` until then.

    **Errors**

    A degraded service still returns HTTP 200; `status` is the signal, not the
    HTTP status. There are no endpoint-specific 4xx errors. An unexpected
    server error returns HTTP 500.
    """
    snapshot = monitoring.snapshot()
    batches_total = snapshot["batches_total"]
    assert isinstance(statuses, dict)
    return ReadinessResponse(
        status="degraded" if statuses["rejected"] else "ready",
        batches_processed=snapshot["batches_total"],
    )


@app.get(
    "/model",
    tags=["operations"],
    summary="Model metadata",
    response_model=ModelInformationResponse,
    responses={
        200: {"description": "Version and configuration state of the anomaly-detection model."},
        500: {"description": "Unexpected server error."},
    },
)
def model_information() -> ModelInformationResponse:
    """Return metadata for the C1 anomaly-detection model.

    **Errors**

    There are no endpoint-specific 4xx errors. An unexpected server error
    returns HTTP 500.
    """
    return ModelInformationResponse(
        model_version="untrained",
        status="not_configured",
    )


@app.post(
    "/quality/batches",
    tags=["quality"],
    summary="Validate, clean, and score a batch",
    response_model=BatchResponse,
    responses={
        200: {
            "description": (
                "Batch processed. The response contains a summary and every input "
                "record with its disposition. HTTP 200 is returned even when "
                "`summary.status` is `rejected`."
            )
        },
        422: {
            "model": ValidationErrorResponse,
            "description": (
                "The request body does not match `BatchRequest`: wrong types, "
                "unknown fields, `NaN`, or `Infinity`. Row-level data problems "
                "do not cause 422; they are reported per record."
            ),
        },
        500: {"description": "Unexpected server error."},
    },
)
def process_quality_batch(batch: BatchRequest) -> BatchResponse:
    """Run the full data-quality pipeline on one batch of sensor records.

    **Input**

    - `batch_id`: caller-defined identifier, echoed in the response summary.
    - `records`: raw sensor rows. Input order does not matter; the response is
      sorted by machine ID and timestamp. An empty array is valid and returns an
      empty summary.

    **Cleaning rules**

    - **Missing data:** below 5% of rows with a missing sensor, values are
      imputed with the median for the operating mode; between 5% and 10%, the
      affected rows are dropped; above 10%, the whole batch is rejected.
      Batches smaller than 100 rows are never rejected as a whole: their
      affected rows are imputed below 5% and dropped otherwise.
    - **Timestamp:** must be a real `YYYY-MM-DD HH:MM:SS` date and not in the
      future; otherwise the row is quarantined.
    - **Machine ID:** must match `M###` after trimming and uppercasing;
      otherwise the row is quarantined.
    - **Operating mode:** case-insensitive `NORMAL`, `HIGH_LOAD`, `IDLE`, or
      `OVERLOAD`; unknown values are flagged and normalized to `NORMAL`.
    - **Physical bounds:** impossible sensor values are quarantined; suspect
      temperature or vibration spikes are kept with `suspect_sensor_spike`.
    - **Duplicates:** exact copies are excluded; conflicting readings for the
      same machine and timestamp are both quarantined.
    - **Labels:** an empty `anomaly_type` becomes `normal`; a
      `failure_probability_gt` outside `[0, 1]` is clipped.
    - **Guardrails:** concept drift, out-of-distribution values, and
      low-confidence probabilities mark the record `degraded` and apply a
      conservative fallback.

    **Output**

    `summary.status` is one of:

    - `processed`: no record was quarantined. Exact duplicates may still have
      been excluded.
    - `partially_processed`: at least one record was quarantined, but the batch
      was not fully rejected.
    - `rejected`: every record was quarantined, for example because the batch
      exceeded the missing-data threshold or every row failed validation.

    `records` contains one entry per submitted record, including quarantined
    and duplicate-excluded rows, so callers can audit every decision.

    **Errors**

    - `422`: the JSON body violates `BatchRequest` (unknown field, wrong type,
      missing required field, `NaN`, or `Infinity`). The body is a
      `ValidationErrorResponse`.
    - `500`: unexpected server error; the body is not guaranteed to be JSON.

    Row-level data problems never produce an error status. They are reported in
    the `disposition`, `flags`, `quarantine_reason`, and `summary.reasons`
    fields of the HTTP 200 response. HTTP 200 is also returned when the whole
    batch is rejected; inspect `summary.status`.
    """
    processed, summary = process_batch(batch)
    return BatchResponse(summary=summary, records=processed)


@app.get(
    "/metrics",
    tags=["operations"],
    summary="Prometheus metrics",
    response_class=PlainTextResponse,
    responses={
        200: {
            "description": "Current counter values in Prometheus text exposition format.",
            "content": {"text/plain": {"schema": {"type": "string"}}},
        },
        404: {
            "description": (
                "No batch with the requested `batch_id` has been processed since startup."
            ),
            "content": {
                "application/json": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "detail": {
                                "type": "string",
                                "description": "Human-readable explanation of the error.",
                            }
                        },
                        "required": ["detail"],
                    }
                }
            },
        },
        422: {
            "description": "`batch_id` is present but empty.",
            "content": {
                "application/json": {
                    "schema": {"$ref": "#/components/schemas/ValidationErrorResponse"}
                }
            },
        },
        500: {"description": "Unexpected server error."},
    },
)
def metrics(
    # `str`, not `str | None`: an absent query parameter means "process-wide
    # view", so the OpenAPI schema must not advertise `null` as a batch ID.
    batch_id: str = Query(
        default=None,
        min_length=1,
        description=(
            "Return counters for the most recent batch with this caller-defined ID. "
            "Omit the parameter to return process-wide counters."
        ),
        examples=["batch-2026-12-07-001"],
    ),
) -> PlainTextResponse:
    """Expose operational counters for Prometheus scraping.

    Without `batch_id`, the response contains process-wide counters for batches,
    records, dispositions, model guardrails, and concept drift. With `batch_id`,
    it contains the batch-scoped counters for the most recent batch with that ID;
    model-behavior counters are process-global and are omitted from this view.
    The per-batch view is intended for diagnostics: Prometheus should scrape
    `/metrics` without `batch_id`. Metrics are in-memory and reset when the
    service restarts. The response is not cached (`Cache-Control: no-store`).

    **Errors**

    - `404`: no batch with the requested `batch_id` has been processed since
      startup.
    - `422`: `batch_id` was provided as an empty string.
    - `500`: unexpected server error.
    """
    if batch_id is None:
        text = monitoring.prometheus_text()
    else:
        try:
            text = monitoring.batch_prometheus_text(batch_id)
        except KeyError:
            raise HTTPException(
                status_code=404,
                detail=f"No batch has been processed with batch_id '{batch_id}'.",
            ) from None
    return PlainTextResponse(
        text,
        media_type="text/plain",
        headers={"Cache-Control": "no-store"},
    )


# ==============================================================================
# Version 1 API endpoints (old unversioned paths stay active as deprecated backups)
# ==============================================================================
@v1_router.get("/model", tags=["operations"], response_model=ModelInfoResponse)
@app.get(
    "/model",
    tags=["operations"],
    response_model=ModelInfoResponse,
    deprecated=True,
    include_in_schema=False,
)
def model_information() -> ModelInfoResponse:
    detector = get_detector()
    manifest = detector.manifest or {}
    training_data = manifest.get("training_data", {})
    verified = detector.artifact_verified
    return ModelInfoResponse(
        model_name=manifest.get("name", "anomaly_detector_rf"),
        model_version=manifest.get("version", "unknown"),
        status="loaded" if verified else "unverified",
        artifact_verified=verified,
        artifact_sha256=detector.artifact_sha256,
        trained_at=manifest.get("trained_at"),
        training_data_start=training_data.get("start"),
        training_data_end=training_data.get("end_exclusive"),
        labels=detector.labels,
    )


@v1_router.post(
    "/quality/batches",
    tags=["quality"],
    response_model=BatchResponse,
    responses={409: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
)
@app.post(
    "/quality/batches",
    tags=["quality"],
    response_model=BatchResponse,
    responses={409: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
    deprecated=True,
    include_in_schema=False,
)
def process_quality_batch(batch: BatchRequest) -> BatchResponse:
    _ensure_chronological(batch)
    processed, summary = process_batch(batch)
    return BatchResponse(summary=summary, records=processed)


app.include_router(v1_router)
