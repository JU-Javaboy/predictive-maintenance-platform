"""Pydantic models and OpenAPI documentation for the C1 sensor-quality API.

The models describe a raw sensor row, a batch request, the per-record result,
and the batch summary returned by ``POST /quality/batches``. The field
descriptions and examples are rendered in the interactive Swagger UI.
"""

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

_EXAMPLE_SENSOR_RECORD = {
    "timestamp": "2012-01-14 00:00:00",
    "machine_id": "M001",
    "operating_mode": "NORMAL",
    "temperature": 57.0,
    "vibration": 3.5,
    "pressure": 97.0,
    "rpm": 1650.0,
    "power": 230.0,
    "anomaly": False,
    "anomaly_type": "normal",
    "failure_probability_gt": 0.12,
    "failure_in_7_days": False,
    "remaining_useful_life_hours": 750.0,
    "failure_type": "cooling_failure",
    "important_features": "temperature",
    "maintenance_action": "repair_cooling_system",
    "priority": "low",
    "concept_drift_active": False,
}


class RecordDisposition(str, Enum):
    """Final outcome assigned to one sensor record.

    - `valid`: the row is clean and ready to use.
    - `needs_repair`: a sensor value is missing (intermediate state only).
    - `repaired`: a missing sensor value was filled in.
    - `quarantined`: the row is unusable and was set aside.
    - `duplicate_excluded`: the row is an exact copy and was skipped.
    """

    VALID = "valid"
    NEEDS_REPAIR = "needs_repair"
    REPAIRED = "repaired"
    QUARANTINED = "quarantined"
    DUPLICATE_EXCLUDED = "duplicate_excluded"


class SensorRecord(BaseModel):
    """One raw sensor reading with the 18 columns of the source dataset.

    Only `timestamp`, `machine_id`, and `operating_mode` are required by the
    JSON schema, and all three may be `null`. Null or malformed values are
    handled per row by the cleaning pipeline instead of rejecting the whole
    batch. See `POST /quality/batches` for the complete set of cleaning rules.
    """

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={"examples": [_EXAMPLE_SENSOR_RECORD]},
    )

    timestamp: str | None = Field(
        ...,
        description=(
            "Reading timestamp in `YYYY-MM-DD HH:MM:SS` format. It must be a real "
            "date and must not be in the future; otherwise the row is quarantined."
        ),
        examples=["2012-01-14 00:00:00"],
    )
    machine_id: str | None = Field(
        ...,
        description=(
            "Machine identifier in `M###` format (for example `M001`). Surrounding "
            "whitespace is trimmed and the value is uppercased before validation."
        ),
        examples=["M001"],
    )
    operating_mode: str | None = Field(
        ...,
        description=(
            "Machine operating mode: `NORMAL`, `HIGH_LOAD`, `IDLE`, or `OVERLOAD` "
            "(case-insensitive). Unknown values are flagged `unknown_operating_mode` "
            "and normalized to `NORMAL`."
        ),
        examples=["NORMAL"],
    )

    temperature: float | None = Field(
        default=None,
        description=(
            "Temperature in degrees Celsius. `null` means the sensor missed the "
            "reading; missing-data handling depends on the batch-level tier."
        ),
        examples=[57.0],
    )
    vibration: float | None = Field(
        default=None,
        description=(
            "Vibration speed in mm/s. `null` means the sensor missed the reading; "
            "missing-data handling depends on the batch-level tier."
        ),
        examples=[3.5],
    )
    pressure: float | None = Field(
        default=None,
        description=(
            "Pressure in kPa. `null` means the sensor missed the reading; "
            "missing-data handling depends on the batch-level tier."
        ),
        examples=[97.0],
    )
    rpm: float | None = Field(
        default=None,
        description=(
            "Motor speed in rotations per minute. `null` means the sensor missed "
            "the reading; missing-data handling depends on the batch-level tier."
        ),
        examples=[1650.0],
    )
    power: float | None = Field(
        default=None,
        description=(
            "Power consumption in kW. `null` means the sensor missed the reading; "
            "missing-data handling depends on the batch-level tier."
        ),
        examples=[230.0],
    )

    anomaly: bool = Field(
        default=False,
        description="Ground-truth sensor anomaly flag from the source dataset.",
        examples=[False],
    )
    anomaly_type: str | None = Field(
        default=None,
        description=(
            "Sensor anomaly label: `missing_value`, `sensor_frozen`, `sensor_spike`, "
            "or `normal`. An empty or `null` value is normalized to `normal`."
        ),
        examples=["normal"],
    )

    failure_probability_gt: float | None = Field(
        default=None,
        description=(
            "Ground-truth probability of failure, from 0 to 1. Values outside that "
            "range are clipped and flagged `failure_probability_clipped`."
        ),
        examples=[0.12],
    )
    failure_in_7_days: bool = Field(
        default=False,
        description="True if the machine is labeled as failing within 7 days.",
        examples=[False],
    )
    remaining_useful_life_hours: float | None = Field(
        default=None,
        description="Ground-truth remaining useful life in hours before failure.",
        examples=[750.0],
    )
    failure_type: str | None = Field(
        default=None,
        description=(
            "Failure mode label preserved for downstream C2/C3 use, for example "
            "`bearing_failure`, `cooling_failure`, `pressure_leak`, or "
            "`motor_imbalance`."
        ),
        examples=["cooling_failure"],
    )
    important_features: str | None = Field(
        default=None,
        description="Sensors that explain the predicted failure, as a comma-separated label.",
        examples=["temperature,vibration"],
    )
    maintenance_action: str | None = Field(
        default=None,
        description="Recommended maintenance action preserved for downstream C3 use.",
        examples=["repair_cooling_system"],
    )
    priority: str | None = Field(
        default=None,
        description="Expected maintenance urgency: `low`, `medium`, or `high`.",
        examples=["low"],
    )
    concept_drift_active: bool = Field(
        default=False,
        description=(
            "True if the machine is known to be behaving differently from the "
            "training distribution. Activates the conservative model fallback."
        ),
        examples=[False],
    )


class BatchRequest(BaseModel):
    """A batch of raw sensor records submitted for validation and cleaning."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "batch_id": "batch-2026-12-07-001",
                    "records": [_EXAMPLE_SENSOR_RECORD],
                }
            ]
        },
    )

    batch_id: str = Field(
        ...,
        description="Caller-defined batch identifier, echoed in the response summary.",
        examples=["batch-2026-12-07-001"],
    )
    records: list[SensorRecord] = Field(
        ...,
        description=(
            "Raw sensor rows in this batch. Input order does not matter: the "
            "response is sorted by machine ID and timestamp."
        ),
    )


class ProcessedRecord(BaseModel):
    """One sensor record with its final disposition, flags, and model guardrails."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "record": _EXAMPLE_SENSOR_RECORD,
                    "disposition": "valid",
                    "flags": [],
                    "quarantine_reason": None,
                    "model_status": "normal",
                    "fallback": "none",
                    "model_warnings": [],
                }
            ]
        }
    )

    record: SensorRecord = Field(
        ...,
        description=(
            "Cleaned record. Imputed sensor values are replaced with the median "
            "for the record's operating mode."
        ),
    )
    disposition: RecordDisposition = Field(
        ...,
        description=(
            "Final outcome for the row: `valid` (clean), `repaired` (missing values "
            "imputed), `quarantined` (unusable), or `duplicate_excluded` (exact "
            "copy). `needs_repair` is an intermediate state and does not appear in "
            "final responses."
        ),
    )
    flags: list[str] = Field(
        default_factory=list,
        description=(
            "Machine-readable findings, such as `missing_temperature_imputed`, "
            "`suspect_sensor_spike`, `duplicate_conflict`, or "
            "`failure_probability_clipped`."
        ),
    )
    quarantine_reason: str | None = Field(
        default=None,
        description=(
            "Human-readable reason when the row is quarantined or excluded as an exact duplicate."
        ),
    )
    model_status: Literal["normal", "degraded"] = Field(
        default="normal",
        description=(
            "Guardrail status for the row: `degraded` when concept drift, an "
            "out-of-distribution value, or a low-confidence probability is detected."
        ),
    )
    fallback: Literal["none", "conservative"] = Field(
        default="none",
        description=(
            "`conservative` when the guardrails clear `failure_probability_gt`; otherwise `none`."
        ),
    )
    model_warnings: list[str] = Field(
        default_factory=list,
        description=(
            "Guardrail warnings: `concept_drift_active`, `out_of_distribution`, "
            "and/or `low_confidence`."
        ),
    )


class QualityReportSummary(BaseModel):
    """Aggregate quality report for one processed batch."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "batch_id": "batch-2026-12-07-001",
                    "received": 1,
                    "accepted": 1,
                    "repaired": 0,
                    "quarantined": 0,
                    "duplicates_excluded": 0,
                    "status": "processed",
                    "reasons": [],
                }
            ]
        }
    )

    batch_id: str = Field(
        ...,
        description="Batch identifier echoed from the request.",
        examples=["batch-2026-12-07-001"],
    )
    received: int = Field(..., ge=0, description="Number of records received in the batch.")
    accepted: int = Field(
        ...,
        ge=0,
        description="Records kept in the cleaned output: `valid` plus `repaired`.",
    )
    repaired: int = Field(
        default=0,
        ge=0,
        description="Records whose missing sensor values were imputed.",
    )
    quarantined: int = Field(
        ...,
        ge=0,
        description=(
            "Records set aside because they are unusable. Exact duplicates are "
            "counted separately in `duplicates_excluded`."
        ),
    )
    duplicates_excluded: int = Field(
        ...,
        ge=0,
        description="Exact duplicate records skipped.",
    )
    status: Literal["processed", "partially_processed", "rejected"] = Field(
        default="processed",
        description=(
            "Batch outcome: `processed` (no record quarantined; exact duplicates "
            "may have been excluded), `partially_processed` (at least one record "
            "quarantined), or `rejected` (every record quarantined, for example "
            "after the missing-data threshold or row-level validation failures)."
        ),
    )
    reasons: list[str] = Field(
        default_factory=list,
        description=(
            "Human-readable reasons explaining quarantined or excluded records, "
            "for example the batch-level missing-data threshold."
        ),
    )


class BatchResponse(BaseModel):
    """Response body for ``POST /quality/batches``."""

    summary: QualityReportSummary = Field(
        ...,
        description="Aggregate counts and outcome for the batch.",
    )
    records: list[ProcessedRecord] = Field(
        ...,
        description=(
            "Every record from the request, sorted by machine ID and timestamp, "
            "including quarantined and duplicate-excluded rows."
        ),
    )


class HealthResponse(BaseModel):
    """Liveness response for ``GET /health``."""

    status: Literal["ok"] = Field(
        default="ok",
        description="Always `ok` while the process can serve requests.",
    )
    service: Literal["c1-sensor-quality"] = Field(
        default="c1-sensor-quality",
        description="Service identifier.",
    )


class ReadinessResponse(BaseModel):
    """Readiness response for ``GET /ready``."""

    status: Literal["ready", "degraded"] = Field(
        ...,
        description=(
            "`degraded` after at least one rejected batch since process start; otherwise `ready`."
        ),
    )
    service: Literal["c1-sensor-quality"] = Field(
        default="c1-sensor-quality",
        description="Service identifier.",
    )
    batches_processed: int = Field(
        ...,
        ge=0,
        description="Number of batches processed since process start.",
    )


class ModelInformationResponse(BaseModel):
    """Model metadata for ``GET /model``."""

    model_version: str = Field(
        ...,
        description="Version identifier of the active anomaly-detection model.",
        examples=["untrained"],
    )
    status: str = Field(
        ...,
        description=(
            "Model integration state. The current HTTP API returns "
            "`not_configured`; the trained detector is available as an offline "
            "Python module but is not invoked by this endpoint yet."
        ),
        examples=["not_configured"],
    )


class ValidationErrorItem(BaseModel):
    """One validation error inside a 422 response."""

    loc: list[str | int] = Field(
        ...,
        description="Path to the invalid field, such as `['body', 'records', 0, 'temperature']`.",
        examples=[["body", "records", 0, "temperature"]],
    )
    msg: str = Field(..., description="Human-readable description of the problem.")
    type: str = Field(
        ...,
        description="Machine-readable error type, such as `float_type` or `extra_forbidden`.",
        examples=["float_type"],
    )
    input: Any = Field(
        default=None,
        description="The rejected input value, when FastAPI can include it.",
    )
    ctx: dict[str, Any] | None = Field(
        default=None,
        description="Additional error context, when available.",
    )


class ValidationErrorResponse(BaseModel):
    """Response body for HTTP 422 request-validation failures."""

    detail: list[ValidationErrorItem] = Field(
        ...,
        description="One entry per validation error detected in the request.",
    )

class CorrectedSensorRecord(BaseModel):
    """One raw sensor reading with the 18 columns of the source dataset.

    Only `timestamp`, `machine_id`, and `operating_mode` are required by the
    JSON schema, and all three may be `null`. Null or malformed values are
    handled per row by the cleaning pipeline instead of rejecting the whole
    batch. See `POST /quality/batches` for the complete set of cleaning rules.
    """

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={"examples": [_EXAMPLE_SENSOR_RECORD]},
    )

    timestamp: str | None = Field(
        ...,
        description=(
            "Reading timestamp in `YYYY-MM-DD HH:MM:SS` format. It must be a real "
            "date and must not be in the future; otherwise the row is quarantined."
        ),
        examples=["2012-01-14 00:00:00"],
    )
    machine_id: str | None = Field(
        ...,
        description=(
            "Machine identifier in `M###` format (for example `M001`). Surrounding "
            "whitespace is trimmed and the value is uppercased before validation."
        ),
        examples=["M001"],
    )
    operating_mode: str | None = Field(
        ...,
        description=(
            "Machine operating mode: `NORMAL`, `HIGH_LOAD`, `IDLE`, or `OVERLOAD` "
            "(case-insensitive). Unknown values are flagged `unknown_operating_mode` "
            "and normalized to `NORMAL`."
        ),
        examples=["NORMAL"],
    )

    temperature: float | None = Field(
        default=None,
        description=(
            "Temperature in degrees Celsius. `null` means the sensor missed the "
            "reading; missing-data handling depends on the batch-level tier."
        ),
        examples=[57.0],
    )
    vibration: float | None = Field(
        default=None,
        description=(
            "Vibration speed in mm/s. `null` means the sensor missed the reading; "
            "missing-data handling depends on the batch-level tier."
        ),
        examples=[3.5],
    )
    pressure: float | None = Field(
        default=None,
        description=(
            "Pressure in kPa. `null` means the sensor missed the reading; "
            "missing-data handling depends on the batch-level tier."
        ),
        examples=[97.0],
    )
    rpm: float | None = Field(
        default=None,
        description=(
            "Motor speed in rotations per minute. `null` means the sensor missed "
            "the reading; missing-data handling depends on the batch-level tier."
        ),
        examples=[1650.0],
    )
    power: float | None = Field(
        default=None,
        description=(
            "Power consumption in kW. `null` means the sensor missed the reading; "
            "missing-data handling depends on the batch-level tier."
        ),
        examples=[230.0],
    )

    anomaly: bool = Field(
        default=False,
        description="Ground-truth sensor anomaly flag from the source dataset.",
        examples=[False],
    )
    anomaly_type: str | None = Field(
        default=None,
        description=(
            "Sensor anomaly label: `missing_value`, `sensor_frozen`, `sensor_spike`, "
            "or `normal`. An empty or `null` value is normalized to `normal`."
        ),
        examples=["normal"],
    )

    failure_probability_gt: float | None = Field(
        default=None,
        description=(
            "Ground-truth probability of failure, from 0 to 1. Values outside that "
            "range are clipped and flagged `failure_probability_clipped`."
        ),
        examples=[0.12],
    )
    failure_in_7_days: bool = Field(
        default=False,
        description="True if the machine is labeled as failing within 7 days.",
        examples=[False],
    )
    remaining_useful_life_hours: float | None = Field(
        default=None,
        description="Ground-truth remaining useful life in hours before failure.",
        examples=[750.0],
    )
    failure_type: str | None = Field(
        default=None,
        description=(
            "Failure mode label preserved for downstream C2/C3 use, for example "
            "`bearing_failure`, `cooling_failure`, `pressure_leak`, or "
            "`motor_imbalance`."
        ),
        examples=["cooling_failure"],
    )
    important_features: str | None = Field(
        default=None,
        description="Sensors that explain the predicted failure, as a comma-separated label.",
        examples=["temperature,vibration"],
    )
    maintenance_action: str | None = Field(
        default=None,
        description="Recommended maintenance action preserved for downstream C3 use.",
        examples=["repair_cooling_system"],
    )
    priority: str | None = Field(
        default=None,
        description="Expected maintenance urgency: `low`, `medium`, or `high`.",
        examples=["low"],
    )
    concept_drift_active: bool = Field(
        default=False,
        description=(
            "True if the machine is known to be behaving differently from the "
            "training distribution. Activates the conservative model fallback."
        ),
        examples=[False],
    )
    rpm_corrected: float = Field(
            default=False,
            description=(
                "RPM value corrected for sensor drift. "
            ),
            examples=[False],
    )
    quality_disposition: str | None = Field(
                default=None,
                description=(
                    "Information on the quality of the sensor reading. "
                ),
                examples=["none"],
    )
    quality_flags: str | None = Field(
                    default=None,
                    description=(
                        "Flags indicating issues with the sensor reading. "
                    ),
                    examples=["none"],
        )

class CorrectedBatchRequest(BaseModel):
    """A batch of raw sensor records submitted for validation and cleaning."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "batch_id": "batch-2026-12-07-001",
                    "records": [_EXAMPLE_SENSOR_RECORD],
                }
            ]
        },
    )

    batch_id: str = Field(
        ...,
        description="Caller-defined batch identifier, echoed in the response summary.",
        examples=["batch-2026-12-07-001"],
    )
    records: list[CorrectedSensorRecord] = Field(
        ...,
        description=(
            "Raw sensor rows in this batch. Input order does not matter: the "
            "response is sorted by machine ID and timestamp."
        ),
    )

class CorrectedProcessedRecord(BaseModel):
    """One sensor record with its final disposition, flags, and model guardrails."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "record": _EXAMPLE_SENSOR_RECORD,
                    "disposition": "valid",
                    "flags": [],
                    "quarantine_reason": None,
                    "model_status": "normal",
                    "fallback": "none",
                    "model_warnings": [],
                }
            ]
        }
    )

    record: CorrectedSensorRecord = Field(
        ...,
        description=(
            "Cleaned record. Imputed sensor values are replaced with the median "
            "for the record's operating mode."
        ),
    )
    disposition: RecordDisposition = Field(
        ...,
        description=(
            "Final outcome for the row: `valid` (clean), `repaired` (missing values "
            "imputed), `quarantined` (unusable), or `duplicate_excluded` (exact "
            "copy). `needs_repair` is an intermediate state and does not appear in "
            "final responses."
        ),
    )
    flags: list[str] = Field(
        default_factory=list,
        description=(
            "Machine-readable findings, such as `missing_temperature_imputed`, "
            "`suspect_sensor_spike`, `duplicate_conflict`, or "
            "`failure_probability_clipped`."
        ),
    )
    quarantine_reason: str | None = Field(
        default=None,
        description=(
            "Human-readable reason when the row is quarantined or excluded as an exact duplicate."
        ),
    )
    model_status: Literal["normal", "degraded"] = Field(
        default="normal",
        description=(
            "Guardrail status for the row: `degraded` when concept drift, an "
            "out-of-distribution value, or a low-confidence probability is detected."
        ),
    )
    fallback: Literal["none", "conservative"] = Field(
        default="none",
        description=(
            "`conservative` when the guardrails clear `failure_probability_gt`; otherwise `none`."
        ),
    )
    model_warnings: list[str] = Field(
        default_factory=list,
        description=(
            "Guardrail warnings: `concept_drift_active`, `out_of_distribution`, "
            "and/or `low_confidence`."
        ),
    )
