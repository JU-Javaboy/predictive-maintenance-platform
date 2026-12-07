"""Backward-compatible re-exports of the C1 v1 schemas.

The real schema definitions live in c1_sensor_quality.api.v1.schemas.
This file keeps existing imports working across the codebase.
"""

from c1_sensor_quality.api.v1.schemas import (
    BatchRequest,
    BatchResponse,
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
    ModelInfoResponse,
    ModelInformationResponse,
    ProcessedRecord,
    QualityReportSummary,
    ReadinessResponse,
    RecordDisposition,
    SensorRecord,
)

__all__ = [
    "BatchRequest",
    "BatchResponse",
    "ErrorDetail",
    "ErrorResponse",
    "HealthResponse",
    "ModelInfoResponse",
    "ModelInformationResponse",
    "ProcessedRecord",
    "QualityReportSummary",
    "ReadinessResponse",
    "RecordDisposition",
    "SensorRecord",
]
