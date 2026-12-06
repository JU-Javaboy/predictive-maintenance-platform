"""Version 1 API data shapes for C1.

This file defines the data that goes into and comes out of the C1 API:
1. Request shapes: incoming sensor rows and batches.
2. Response shapes: cleaned rows, batch summaries, and service status replies.
3. Error shapes: one clear format for every API error.
"""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


# ==============================================================================
# 1. Request shapes (data sent into C1)
# ==============================================================================
class SensorRecord(BaseModel):
    """One sensor row with all 18 columns from the data file."""

    # allow_inf_nan=False stops "inf" and "nan" from passing as real numbers
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    # When and where the reading was taken.
    # These can be empty here. Then quality.py sets aside only that row,
    # instead of the schema rejecting the whole batch.
    timestamp: str | None = Field(
        ...,
        description="Date and time of the reading (YYYY-MM-DD HH:MM:SS).",
        examples=["2012-01-14 00:00:00"],
    )
    machine_id: str | None = Field(
        ...,
        description="Which machine the reading is from (for example M001).",
        examples=["M001"],
    )
    operating_mode: str | None = Field(
        ...,
        description="What the machine is doing: NORMAL, HIGH_LOAD, IDLE, or OVERLOAD.",
        examples=["NORMAL"],
    )

    # Sensor readings (empty if the sensor missed a reading)
    temperature: float | None = Field(default=None, description="Temperature in degrees Celsius.")
    vibration: float | None = Field(default=None, description="Vibration speed in mm/s.")
    pressure: float | None = Field(default=None, description="Pressure in kPa.")
    rpm: float | None = Field(default=None, description="Motor speed in rotations per minute.")
    power: float | None = Field(default=None, description="Power used in kW.")

    # Sensor problem labels that came with the dataset
    anomaly: bool = Field(default=False, description="True if the row has a sensor problem.")
    anomaly_type: str | None = Field(
        default=None,
        description="Type of sensor problem (missing_value, sensor_frozen, sensor_spike). C1 sets it to 'normal' if empty.",
    )

    # Failure information for C2 and C3. C1 only keeps the probability between 0 and 1.
    failure_probability_gt: float | None = Field(
        default=None, description="Chance of failure, from 0 to 1."
    )
    failure_in_7_days: bool = Field(
        default=False, description="True if the machine breaks within 7 days."
    )
    remaining_useful_life_hours: float | None = Field(
        default=None, description="Hours left before the machine breaks."
    )
    failure_type: str | None = Field(default=None, description="Which part is going to break.")
    important_features: str | None = Field(
        default=None, description="Which sensors show the failure coming."
    )
    maintenance_action: str | None = Field(
        default=None, description="Which repair job should be done."
    )
    priority: str | None = Field(
        default=None, description="How urgent the repair is: low, medium, or high."
    )
    concept_drift_active: bool = Field(
        default=False, description="True if the machine has started to behave differently."
    )


class BatchRequest(BaseModel):
    """A group of sensor rows that we clean together (one CSV file or one API upload)."""

    model_config = ConfigDict(extra="forbid")

    batch_id: str = Field(
        ...,
        min_length=1,
        description="Name or ID of this batch. Cannot be empty.",
        examples=["batch-001"],
    )
    records: list[SensorRecord] = Field(..., description="The sensor rows in this batch.")


# ==============================================================================
# 2. Response shapes (data sent back by C1)
# ==============================================================================
class RecordDisposition(str, Enum):
    """The status C1 gives each row after checking it.

    - valid: the row is clean and ready to use.
    - needs_repair: a sensor value is missing and we have not filled it in yet.
    - repaired: we filled in the missing value.
    - quarantined: the row is bad (for example a broken date or a negative speed), so we set it aside.
    - duplicate_excluded: the row is an exact copy of another row, so we skip it.
    """

    VALID = "valid"
    NEEDS_REPAIR = "needs_repair"
    REPAIRED = "repaired"
    QUARANTINED = "quarantined"
    DUPLICATE_EXCLUDED = "duplicate_excluded"


class ProcessedRecord(BaseModel):
    """A sensor row together with its status and any flags."""

    record: SensorRecord
    disposition: RecordDisposition
    flags: list[str] = Field(default_factory=list)
    quarantine_reason: str | None = None
    predicted_anomaly_type: str | None = None
    anomaly_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    model_status: Literal["normal", "degraded"] = "normal"
    fallback: Literal["none", "conservative"] = "none"
    model_warnings: list[str] = Field(default_factory=list)


class QualityReportSummary(BaseModel):
    """Summary of a cleaned batch: how many rows we kept, fixed, or set aside."""

    batch_id: str
    received: int = Field(..., description="Number of rows we got.")
    accepted: int = Field(
        ..., description="Rows we kept in the cleaned data (valid plus repaired)."
    )
    repaired: int = Field(default=0, description="Rows where we filled in a missing sensor value.")
    quarantined: int = Field(..., description="Bad rows we set aside.")
    duplicates_excluded: int = Field(..., description="Exact copies we skipped.")
    status: Literal["processed", "partially_processed", "rejected"] = "processed"
    reasons: list[str] = Field(default_factory=list, description="Why rows were set aside.")


class BatchResponse(BaseModel):
    """Full API reply after C1 cleans a batch of sensor rows."""

    summary: QualityReportSummary
    records: list[ProcessedRecord]


class HealthResponse(BaseModel):
    """Reply from GET /health showing that the service is running."""

    status: Literal["ok"]
    service: str


class ReadinessResponse(BaseModel):
    """Reply from GET /ready showing whether the service is ready or degraded."""

    status: Literal["ready", "degraded"]
    service: str
    model_status: Literal["loaded"]
    batches_processed: int


class ModelInfoResponse(BaseModel):
    """Reply from GET /v1/model showing which ML model is deployed.

    The version details come from the manifest stored next to the model file
    (``models/<model>.json``). ``artifact_verified`` is true only when the file
    that was loaded matches the checksum recorded in that manifest.
    """

    model_name: str = Field(description="Model name.", examples=["anomaly_detector_rf"])
    model_version: str = Field(
        description="Semantic version of the deployed model, or 'unknown'.", examples=["1.0.0"]
    )
    status: Literal["loaded", "unverified"] = Field(
        description="'unverified' when the loaded file does not match its manifest."
    )
    artifact_verified: bool = Field(
        description="True when the loaded model file matches the manifest checksum."
    )
    artifact_sha256: str | None = Field(
        default=None, description="SHA-256 of the model file that is actually loaded."
    )
    trained_at: str | None = Field(default=None, description="Date the model was trained.")
    training_data_start: str | None = Field(
        default=None, description="First timestamp of the training data (inclusive)."
    )
    training_data_end: str | None = Field(
        default=None, description="End of the training data (exclusive)."
    )
    labels: list[str] = Field(default_factory=list, description="Labels the model can predict.")


# ==============================================================================
# 3. Error shapes (clear replies when a request fails)
# ==============================================================================
class ErrorDetail(BaseModel):
    """One specific problem found in a request."""

    field: str | None = Field(
        default=None,
        description="Which field had the problem (for example records.0.temperature).",
    )
    message: str = Field(..., description="Plain message explaining what went wrong.")


class ErrorResponse(BaseModel):
    """Standard error reply returned by C1 whenever a request fails."""

    code: str = Field(..., description="Short machine-readable error code.")
    message: str = Field(..., description="Plain message explaining the error.")
    details: list[ErrorDetail] = Field(
        default_factory=list,
        description="List of specific field errors, if any.",
    )
