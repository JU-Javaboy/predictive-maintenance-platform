"""FastAPI app for the C1 Sensor Quality service."""

from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from c1_sensor_quality.api.v1.schemas import (
    BatchRequest,
    BatchResponse,
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
    ModelInfoResponse,
    ReadinessResponse,
)
from c1_sensor_quality.monitoring import monitoring
from c1_sensor_quality.quality import process_batch

app = FastAPI(title="Sensor Quality Service", version="0.1.0")
v1_router = APIRouter(prefix="/v1")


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


# ==============================================================================
# Operational endpoints (kept at root for Docker and monitoring tools)
# ==============================================================================
@app.get("/health", tags=["operations"], response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", service="c1-sensor-quality")


@app.get("/ready", tags=["operations"], response_model=ReadinessResponse)
def readiness() -> ReadinessResponse:
    snapshot = monitoring.snapshot()
    statuses = snapshot["batch_statuses"]
    batches_total = snapshot["batches_total"]
    assert isinstance(statuses, dict)
    assert isinstance(batches_total, int)
    status = "degraded" if statuses["rejected"] else "ready"
    return ReadinessResponse(
        status=status,
        service="c1-sensor-quality",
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
    return ModelInfoResponse(model_version="untrained", status="not_configured")


@v1_router.post(
    "/quality/batches",
    tags=["quality"],
    response_model=BatchResponse,
    responses={422: {"model": ErrorResponse}},
)
@app.post(
    "/quality/batches",
    tags=["quality"],
    response_model=BatchResponse,
    responses={422: {"model": ErrorResponse}},
    deprecated=True,
    include_in_schema=False,
)
def process_quality_batch(batch: BatchRequest) -> BatchResponse:
    processed, summary = process_batch(batch)
    return BatchResponse(summary=summary, records=processed)


app.include_router(v1_router)
