import pandas as pd
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse

from c1_sensor_quality.anomaly_detector import detect_anomaly, get_detector
from c1_sensor_quality.fallback import apply_conservative_fallback, evaluate_model_behavior
from c1_sensor_quality.monitoring import monitoring
from c1_sensor_quality.quality import process_batch
from c1_sensor_quality.schemas import BatchRequest, ProcessedRecord, RecordDisposition

app = FastAPI(title="Sensor Quality Service", version="0.1.0")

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


@app.get("/health", tags=["operations"])
def health() -> dict[str, str]:
    return {"status": "ok", "service": "c1-sensor-quality"}


@app.get("/ready", tags=["operations"])
def readiness() -> dict[str, object]:
    get_detector()
    snapshot = monitoring.snapshot()
    statuses = snapshot["batch_statuses"]
    assert isinstance(statuses, dict)
    return {
        "status": "degraded" if statuses["rejected"] else "ready",
        "service": "c1-sensor-quality",
        "model_status": "loaded",
        "batches_processed": snapshot["batches_total"],
    }


@app.get("/model", tags=["operations"])
def model_information() -> dict[str, object]:
    detector = get_detector()
    return {
        "model": "anomaly_detector_rf",
        "status": "loaded",
        "labels": detector.labels,
    }


@app.post("/quality/batches", tags=["quality"])
def process_quality_batch(batch: BatchRequest) -> dict[str, object]:
    processed, summary = process_batch(batch)
    _add_model_predictions(processed)
    return {"summary": summary, "records": processed}


@app.get("/metrics", tags=["operations"], response_class=PlainTextResponse)
def metrics() -> PlainTextResponse:
    return PlainTextResponse(
        monitoring.prometheus_text(),
        media_type="text/plain",
        headers={"Cache-Control": "no-store"},
    )
