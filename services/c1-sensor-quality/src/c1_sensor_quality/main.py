"""FastAPI app for the C1 Sensor Quality service."""

import pandas as pd
from fastapi import APIRouter, FastAPI, Request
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
    ModelInfoResponse,
    ProcessedRecord,
    ReadinessResponse,
    RecordDisposition,
)
from c1_sensor_quality.fallback import apply_conservative_fallback, evaluate_model_behavior
from c1_sensor_quality.monitoring import monitoring
from c1_sensor_quality.quality import TIMESTAMP_FORMAT, process_batch

app = FastAPI(title="Sensor Quality Service", version="0.1.0")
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


# ==============================================================================
# Operational endpoints (kept at root for Docker and monitoring tools)
# ==============================================================================
@app.get("/health", tags=["operations"], response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", service="c1-sensor-quality")


@app.get("/ready", tags=["operations"], response_model=ReadinessResponse)
def readiness() -> ReadinessResponse:
    get_detector()
    snapshot = monitoring.snapshot()
    batches_total = snapshot["batches_total"]
    assert isinstance(batches_total, int)
    status = "degraded" if snapshot["last_batch_status"] == "rejected" else "ready"
    return ReadinessResponse(
        status=status,
        service="c1-sensor-quality",
        model_status="loaded",
        batches_processed=batches_total,
    )


@app.get("/metrics", tags=["operations"], response_class=PlainTextResponse)
def metrics() -> PlainTextResponse:
    return PlainTextResponse(
        monitoring.prometheus_text(),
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
    _add_model_predictions(processed)
    return BatchResponse(summary=summary, records=processed)


app.include_router(v1_router)
