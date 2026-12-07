"""FastAPI application for the C1 sensor-quality service.

The module exposes the batch-cleaning pipeline over HTTP and defines the
OpenAPI metadata rendered by the interactive Swagger UI at ``/docs``.
"""

import pandas as pd
from fastapi import APIRouter, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from c1_sensor_quality.anomaly_detector import (
    OutOfOrderBatchError,
    detect_anomaly,
    get_detector,
)
from c1_sensor_quality.api.v1.schemas import (
    BatchRequest,
    BatchResponse,
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
    ModelInformationResponse,
    ProcessedRecord,
    ReadinessResponse,
    RecordDisposition,
)
from c1_sensor_quality.fallback import apply_conservative_fallback, evaluate_model_behavior
from c1_sensor_quality.monitoring import monitoring
from c1_sensor_quality.quality import TIMESTAMP_FORMAT, process_batch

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
5. **Anomaly model:** `valid` and `repaired` records are scored by the
   anomaly detector, which returns a predicted anomaly type and a confidence.
6. **Model guardrails:** concept drift, out-of-distribution values, and
   low-confidence probabilities mark a record as `degraded` and apply a
   conservative fallback that withholds the model's label.

### Versioning

Business endpoints are versioned under `/v1`. The operational endpoints
(`/health`, `/ready`, `/metrics`) stay unversioned for orchestration and
monitoring tools. The old unversioned `/quality/batches` and `/model` paths still
work but are deprecated and hidden from this documentation.

### Errors

Every failed request (404, 405, 409, 422) returns the same `ErrorResponse` body with
a machine-readable `code`, a `message`, and per-field `details`.

### Important behavior

- `POST /v1/quality/batches` returns **HTTP 200 for every syntactically valid
  request**, including batches whose `summary.status` is `rejected`. Inspect
  the summary to determine the outcome; HTTP 422 is reserved for malformed
  request bodies.
- Batches and reports are not persisted between requests, and metrics reset
  when the process restarts. The anomaly detector keeps a 7-day same-machine
  history in memory, so batches must be sent in chronological order.
- `GET /metrics?batch_id=...` returns the in-memory counters for the most recent
  batch with that ID. Batch counters are retained until the process restarts.
- `GET /v1/model` reports the deployed model: its Hugging Face repository,
  revision, and the commit SHA of the artifact that is running.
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
v1_router = APIRouter(prefix="/v1")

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


# ==============================================================================
# Error handlers (every error comes back in our standard ErrorResponse shape)
# ==============================================================================
@app.exception_handler(RequestValidationError)
def handle_validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
    """Turns FastAPI validation errors into our standard ErrorResponse format."""
    details = []
    for err in exc.errors():
        # Drop the leading "body" word so the field name is easier to read
        parts = [str(part) for part in err.get("loc", ()) if part != "body"]
        field_name = ".".join(parts) if parts else None
        details.append(ErrorDetail(field=field_name, message=err["msg"]))

    error = ErrorResponse(
        code="validation_error",
        message="The request data is not valid.",
        details=details,
    )
    return JSONResponse(status_code=422, content=error.model_dump())


@app.exception_handler(StarletteHTTPException)
def handle_http_error(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Turns HTTP errors (like 404 or 405) into our standard ErrorResponse format."""
    code = "not_found" if exc.status_code == 404 else "http_error"
    error = ErrorResponse(
        code=code,
        message=str(exc.detail),
    )
    return JSONResponse(status_code=exc.status_code, content=error.model_dump())


@app.exception_handler(OutOfOrderBatchError)
def handle_out_of_order_batch(_request: Request, exc: OutOfOrderBatchError) -> JSONResponse:
    """A batch that starts before the previous one ended is a client error (409)."""
    error = ErrorResponse(
        code="out_of_order_batch",
        message=(
            "Batches must be sent in chronological order. This batch starts at "
            f"{exc.earliest}, before the last accepted reading at {exc.last_timestamp}."
        ),
        details=[
            ErrorDetail(
                field="records",
                message=f"Send readings later than {exc.last_timestamp}.",
            )
        ],
    )
    return JSONResponse(status_code=409, content=error.model_dump())


def _ensure_chronological(batch: BatchRequest) -> None:
    """Refuse an out-of-order batch before it is cleaned, counted or scored.

    Only timestamps that parse are compared; rows with broken timestamps are
    quarantined later by the quality rules.
    """
    raw = pd.Series([(record.timestamp or "").strip() for record in batch.records], dtype=str)
    timestamps = pd.to_datetime(raw, format=TIMESTAMP_FORMAT, errors="coerce").dropna()
    get_detector().ensure_chronological(timestamps)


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

    The first call loads the anomaly model, so the service is only reported
    ready once the model is in memory. The service reports `degraded` when the
    most recent batch was rejected, because a rejected batch signals a
    data-quality problem, and returns to `ready` after the next batch that is
    not rejected. The state is held in memory and resets when the process
    restarts.

    **Errors**

    A degraded service still returns HTTP 200; `status` is the signal, not the
    HTTP status. There are no endpoint-specific 4xx errors. An unexpected
    server error returns HTTP 500.
    """
    get_detector()
    snapshot = monitoring.snapshot()
    batches_total = snapshot["batches_total"]
    assert isinstance(batches_total, int)
    return ReadinessResponse(
        status="degraded" if snapshot["last_batch_status"] == "rejected" else "ready",
        batches_processed=batches_total,
    )


_MODEL_RESPONSES: dict[int | str, dict[str, object]] = {
    200: {"description": "Provenance of the deployed anomaly-detection model."},
    500: {"description": "Unexpected server error, for example the model could not be loaded."},
}


@v1_router.get(
    "/model",
    tags=["operations"],
    summary="Model metadata",
    response_model=ModelInformationResponse,
    responses=_MODEL_RESPONSES,
)
@app.get(
    "/model",
    tags=["operations"],
    summary="Model metadata (deprecated, use /v1/model)",
    response_model=ModelInformationResponse,
    responses=_MODEL_RESPONSES,
    deprecated=True,
    include_in_schema=False,
)
def model_information() -> ModelInformationResponse:
    """Return the provenance of the deployed anomaly-detection model.

    The model is downloaded from Hugging Face on first use. `model_version` is
    the commit SHA of the loaded artifact, so it identifies the exact model
    even though the default `champion` revision is a tag that moves on
    promotion. See `docs/model-versioning.md`.

    **Errors**

    There are no endpoint-specific 4xx errors. An unexpected server error,
    such as a failed model download, returns HTTP 500.
    """
    detector = get_detector()
    filename = detector.filename or "anomaly_detector_rf.pkl"
    return ModelInformationResponse(
        model_name=filename.removesuffix(".pkl"),
        model_version=detector.commit_sha or detector.revision or "unknown",
        source=detector.source,
        repository=detector.repo_id,
        revision=detector.revision,
        commit_sha=detector.commit_sha,
        filename=detector.filename,
        sklearn_version=detector.sklearn_version,
        labels=detector.labels,
    )


_BATCH_RESPONSES: dict[int | str, dict[str, object]] = {
    200: {
        "description": (
            "Batch processed. The response contains a summary and every input "
            "record with its disposition and model prediction. HTTP 200 is "
            "returned even when `summary.status` is `rejected`."
        )
    },
    409: {
        "model": ErrorResponse,
        "description": (
            "The batch starts before the last accepted reading. Batches must be "
            "sent in chronological order; the error code is `out_of_order_batch`."
        ),
    },
    422: {
        "model": ErrorResponse,
        "description": (
            "The request body does not match `BatchRequest`: wrong types, "
            "unknown fields, `NaN`, or `Infinity`. Row-level data problems "
            "do not cause 422; they are reported per record."
        ),
    },
    500: {"description": "Unexpected server error."},
}


@v1_router.post(
    "/quality/batches",
    tags=["quality"],
    summary="Validate, clean, and score a batch",
    response_model=BatchResponse,
    responses=_BATCH_RESPONSES,
)
@app.post(
    "/quality/batches",
    tags=["quality"],
    summary="Validate, clean, and score a batch (deprecated, use /v1/quality/batches)",
    response_model=BatchResponse,
    responses=_BATCH_RESPONSES,
    deprecated=True,
    include_in_schema=False,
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
    - **Anomaly model:** `valid` and `repaired` records get a
      `predicted_anomaly_type` and an `anomaly_confidence`. Send batches in
      chronological order: the detector keeps a 7-day same-machine history.
    - **Guardrails:** concept drift, out-of-distribution values, and
      low-confidence probabilities mark the record `degraded` and apply a
      conservative fallback that withholds the model's label.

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
      missing required field, `NaN`, or `Infinity`). The body is an
      `ErrorResponse` with code `validation_error`.
    - `409`: the batch starts before the last accepted reading. The body is an
      `ErrorResponse` with code `out_of_order_batch`; the batch is not counted.
    - `500`: unexpected server error; the body is not guaranteed to be JSON.

    Row-level data problems never produce an error status. They are reported in
    the `disposition`, `flags`, `quarantine_reason`, and `summary.reasons`
    fields of the HTTP 200 response. HTTP 200 is also returned when the whole
    batch is rejected; inspect `summary.status`.
    """
    _ensure_chronological(batch)
    processed, summary = process_batch(batch)
    _add_model_predictions(processed)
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
            "model": ErrorResponse,
            "description": (
                "No batch with the requested `batch_id` has been processed since startup."
            ),
        },
        422: {"model": ErrorResponse, "description": "`batch_id` is present but empty."},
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


app.include_router(v1_router)
