import pandas as pd
from c1_sensor_quality import main as c1_main
from c1_sensor_quality.main import app as c1_sensor_quality_app
from c1_sensor_quality.monitoring import monitoring
from fastapi.testclient import TestClient

client = TestClient(c1_sensor_quality_app)


def _valid_record() -> dict[str, object]:
    return {
        "timestamp": "2012-01-14 00:00:00",
        "machine_id": "M001",
        "operating_mode": "NORMAL",
        "temperature": 57.0,
        "vibration": 3.5,
        "pressure": 97.0,
        "rpm": 1650.0,
        "power": 230.0,
        "anomaly": False,
        "anomaly_type": None,
        "failure_probability_gt": 0.37,
        "failure_in_7_days": False,
        "remaining_useful_life_hours": 750.0,
        "failure_type": "cooling_failure",
        "important_features": "temperature",
        "maintenance_action": "repair_cooling_system",
        "priority": "low",
        "concept_drift_active": False,
    }


def _post_batch(batch_id: str) -> None:
    response = client.post(
        "/quality/batches",
        json={"batch_id": batch_id, "records": [_valid_record()]},
    )
    assert response.status_code == 200


def test_all_services_expose_fastapi_apps() -> None:
    assert c1_sensor_quality_app.title == "Sensor Quality Service"


def test_health_and_readiness_endpoints() -> None:
    health = client.get("/health")
    readiness = client.get("/ready")
    model = client.get("/model")

    assert health.status_code == 200
    assert health.json() == {"status": "ok", "service": "c1-sensor-quality"}
    assert readiness.status_code == 200
    assert readiness.json()["status"] in {"ready", "degraded"}
    assert readiness.json()["model_status"] == "loaded"
    assert model.status_code == 200
    assert model.json()["status"] == "loaded"
    assert model.json()["labels"] == ["normal", "sensor_frozen", "sensor_spike"]


def test_metrics_endpoint_reports_c1_counters() -> None:
    before = monitoring.snapshot()
    monitoring.record_model_behavior(
        predictions=2,
        low_confidence=1,
        concept_drift_detected=1,
    )

    response = client.get("/metrics")

    assert response.status_code == 200
    assert "c1_batches_total" in response.text
    assert "c1_records_received_total" in response.text
    assert f"c1_model_predictions_total {before['model_predictions'] + 2}" in response.text
    assert f"c1_model_low_confidence_total {before['model_low_confidence'] + 1}" in response.text


def test_quality_batch_endpoint_ingestion_to_report() -> None:
    response = client.post(
        "/quality/batches",
        json={"batch_id": "integration-batch", "records": [_valid_record()]},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["summary"]["batch_id"] == "integration-batch"
    assert body["summary"]["accepted"] == 1
    assert body["summary"]["status"] == "processed"
    assert body["records"][0]["disposition"] == "valid"


def test_quality_batch_connects_predictions_to_fallback_and_metrics(monkeypatch) -> None:
    def fake_detect_anomaly(frame: pd.DataFrame) -> pd.DataFrame:
        assert frame["machine_id"].tolist() == ["M002", "M001", "M003"]
        by_position = {
            0: {"anomaly_type": "sensor_spike", "anomaly_confidence": 0.55},
            1: {"anomaly_type": "sensor_frozen", "anomaly_confidence": 0.9},
            2: {"anomaly_type": "normal", "anomaly_confidence": 0.9},
        }
        return pd.DataFrame(
            [by_position[int(position)] for position in frame.index],
            index=frame.index,
        )

    monkeypatch.setattr(c1_main, "detect_anomaly", fake_detect_anomaly)
    before = monitoring.snapshot()
    response = client.post(
        "/quality/batches",
        json={
            "batch_id": "model-monitoring-batch",
            "records": [
                {
                    "timestamp": "2012-01-15 00:00:00",
                    "machine_id": "M001",
                    "operating_mode": "NORMAL",
                    "temperature": 57.0,
                    "vibration": 3.5,
                    "pressure": 97.0,
                    "rpm": 1650.0,
                    "power": 230.0,
                },
                {
                    "timestamp": "2012-01-14 00:00:00",
                    "machine_id": "M002",
                    "operating_mode": "NORMAL",
                    "temperature": 58.0,
                    "vibration": 3.6,
                    "pressure": 98.0,
                    "rpm": 1651.0,
                    "power": 231.0,
                    "concept_drift_active": True,
                },
                {
                    "timestamp": "2012-01-16 00:00:00",
                    "machine_id": "M003",
                    "operating_mode": "NORMAL",
                    "temperature": 59.0,
                    "vibration": 3.7,
                    "pressure": 99.0,
                    "rpm": 1652.0,
                    "power": 232.0,
                },
            ],
        },
    )

    assert response.status_code == 200
    records = response.json()["records"]
    assert records[0]["predicted_anomaly_type"] is None
    assert records[0]["anomaly_confidence"] == 0.55
    assert records[0]["model_warnings"] == ["low_confidence"]
    assert records[1]["predicted_anomaly_type"] is None
    assert records[1]["anomaly_confidence"] == 0.9
    assert records[1]["model_warnings"] == ["concept_drift_active"]
    assert records[2]["predicted_anomaly_type"] == "normal"
    assert records[2]["anomaly_confidence"] == 0.9
    assert records[2]["model_status"] == "normal"

    after = monitoring.snapshot()
    assert after["model_predictions"] == before["model_predictions"] + 3
    assert after["model_low_confidence"] == before["model_low_confidence"] + 1
    assert after["concept_drift_detected"] == before["concept_drift_detected"] + 1


def test_metrics_can_be_filtered_by_batch_id() -> None:
    _post_batch("metrics-filter-batch")

    response = client.get("/metrics", params={"batch_id": "metrics-filter-batch"})

    assert response.status_code == 200
    assert 'c1_batches_total{batch_id="metrics-filter-batch"} 1' in response.text
    assert 'c1_records_received_total{batch_id="metrics-filter-batch"} 1' in response.text
    assert (
        'c1_batch_status_total{batch_id="metrics-filter-batch",status="processed"} 1'
        in response.text
    )
    assert "c1_model_predictions_total" not in response.text


def test_metrics_unknown_batch_id_returns_404() -> None:
    response = client.get("/metrics", params={"batch_id": "missing-batch"})

    assert response.status_code == 404
    assert response.json() == {
        "code": "not_found",
        "message": "No batch has been processed with batch_id 'missing-batch'.",
        "details": [],
    }


def test_metrics_empty_batch_id_returns_422() -> None:
    response = client.get("/metrics?batch_id=")

    assert response.status_code == 422


def test_metrics_escapes_batch_id_in_prometheus_labels() -> None:
    batch_id = 'batch "quoted"\nline'
    _post_batch(batch_id)

    response = client.get("/metrics", params={"batch_id": batch_id})

    assert response.status_code == 200
    assert 'batch_id="batch \\"quoted\\"\\nline"' in response.text


def test_openapi_metrics_batch_id_is_optional_string_not_nullable() -> None:
    parameter = client.get("/openapi.json").json()["paths"]["/metrics"]["get"]["parameters"][0]

    assert parameter["name"] == "batch_id"
    assert parameter["in"] == "query"
    assert parameter["required"] is False
    assert parameter["schema"]["type"] == "string"
    assert "anyOf" not in parameter["schema"]
