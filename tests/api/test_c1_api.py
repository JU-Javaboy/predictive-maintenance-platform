"""HTTP API tests for the C1 Sensor Quality service.

Covers five areas:
1. Health, readiness, and model endpoints (/health, /ready, /v1/model)
2. Successful batch ingestion on POST /v1/quality/batches
3. Missing required fields returning structured 422 errors
4. Invalid values and bad payloads returning structured 422 errors
5. Other HTTP errors (404, 405) and backward-compatible legacy routes
"""

import json
from collections.abc import Iterator
from datetime import datetime, timedelta

import pytest
from c1_sensor_quality.anomaly_detector.constants import DEFAULT_MODEL_PATH
from c1_sensor_quality.main import app
from c1_sensor_quality.monitoring import monitoring
from fastapi.testclient import TestClient

client = TestClient(app)


# ==============================================================================
# Helpers
# ==============================================================================
@pytest.fixture(autouse=True)
def reset_monitoring_state() -> Iterator[None]:
    """Starts and ends every test with fresh counters so tests do not affect each other."""
    monitoring.reset()
    yield
    monitoring.reset()


def make_record_payload(**overrides: object) -> dict[str, object]:
    """Builds one valid sensor row as a JSON-ready dictionary."""
    row: dict[str, object] = {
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
        "failure_probability_gt": 0.12,
        "failure_in_7_days": False,
        "remaining_useful_life_hours": 750.0,
        "failure_type": "cooling_failure",
        "important_features": "temperature",
        "maintenance_action": "repair_cooling_system",
        "priority": "low",
        "concept_drift_active": False,
    }
    row.update(overrides)
    return row


# ==============================================================================
# 1. Health, readiness, and model endpoints
# ==============================================================================
def test_health_returns_ok() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "c1-sensor-quality"}


def test_ready_tracks_batches_and_turns_degraded_on_rejected_batch() -> None:
    # Starts ready with zero batches processed
    initial = client.get("/ready")
    assert initial.status_code == 200
    assert initial.json() == {
        "status": "ready",
        "service": "c1-sensor-quality",
        "model_status": "loaded",
        "batches_processed": 0,
    }

    # Stays ready after a normal batch
    ok_batch = client.post(
        "/v1/quality/batches",
        json={"batch_id": "good-1", "records": [make_record_payload()]},
    )
    assert ok_batch.status_code == 200

    after_good = client.get("/ready")
    assert after_good.status_code == 200
    assert after_good.json()["status"] == "ready"
    assert after_good.json()["batches_processed"] == 1

    # Flips to degraded after a batch where every row is quarantined (rejected)
    bad_row = make_record_payload(rpm=-50.0)
    rejected_batch = client.post(
        "/v1/quality/batches",
        json={"batch_id": "bad-1", "records": [bad_row]},
    )
    assert rejected_batch.status_code == 200
    assert rejected_batch.json()["summary"]["status"] == "rejected"

    after_rejected = client.get("/ready")
    assert after_rejected.status_code == 200
    assert after_rejected.json()["status"] == "degraded"
    assert after_rejected.json()["batches_processed"] == 2

    # Recovers back to ready when the next healthy batch succeeds
    recovered_batch = client.post(
        "/v1/quality/batches",
        json={"batch_id": "good-2", "records": [make_record_payload()]},
    )
    assert recovered_batch.status_code == 200

    after_recovery = client.get("/ready")
    assert after_recovery.status_code == 200
    assert after_recovery.json()["status"] == "ready"
    assert after_recovery.json()["batches_processed"] == 3


def test_v1_model_returns_model_info() -> None:
    response = client.get("/v1/model")

    assert response.status_code == 200
    body = response.json()
    manifest = json.loads(DEFAULT_MODEL_PATH.with_suffix(".json").read_text(encoding="utf-8"))
    assert body["model_name"] == manifest["name"]
    assert body["model_version"] == manifest["version"]
    assert body["status"] == "loaded"
    assert body["artifact_verified"] is True
    assert body["artifact_sha256"] == manifest["artifact"]["sha256"]
    assert body["training_data_start"] == manifest["training_data"]["start"]
    assert body["training_data_end"] == manifest["training_data"]["end_exclusive"]
    assert body["labels"] == manifest["labels"]


# ==============================================================================
# 2. Successful ingestion on POST /v1/quality/batches
# ==============================================================================
def test_v1_ingest_clean_batch() -> None:
    response = client.post(
        "/v1/quality/batches",
        json={"batch_id": "clean-batch", "records": [make_record_payload()]},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["summary"]["batch_id"] == "clean-batch"
    assert body["summary"]["received"] == 1
    assert body["summary"]["accepted"] == 1
    assert body["summary"]["quarantined"] == 0
    assert body["summary"]["status"] == "processed"
    assert body["records"][0]["disposition"] == "valid"


def test_v1_ingest_empty_batch() -> None:
    response = client.post(
        "/v1/quality/batches",
        json={"batch_id": "empty-batch", "records": []},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["summary"]["received"] == 0
    assert body["summary"]["accepted"] == 0
    assert body["records"] == []


def test_v1_ingest_repairs_missing_sensor_below_threshold() -> None:
    # 1 missing temperature out of 25 rows is 4% (under the 5% repair threshold)
    start = datetime(2012, 1, 14)
    records = []
    for hour in range(25):
        timestamp = (start + timedelta(hours=hour)).strftime("%Y-%m-%d %H:%M:%S")
        temperature = None if hour == 24 else 57.0
        records.append(make_record_payload(timestamp=timestamp, temperature=temperature))

    response = client.post(
        "/v1/quality/batches",
        json={"batch_id": "repair-batch", "records": records},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["summary"]["received"] == 25
    assert body["summary"]["accepted"] == 25
    assert body["summary"]["repaired"] == 1
    assert body["summary"]["status"] == "processed"
    assert body["records"][-1]["disposition"] == "repaired"
    assert body["records"][-1]["record"]["temperature"] is not None


def test_v1_ingest_mixed_batch_is_partially_processed() -> None:
    good_row = make_record_payload(timestamp="2012-01-14 00:00:00")
    bad_row = make_record_payload(timestamp="2012-01-14 01:00:00", rpm=-50.0)

    response = client.post(
        "/v1/quality/batches",
        json={"batch_id": "mixed-batch", "records": [good_row, bad_row]},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["summary"]["received"] == 2
    assert body["summary"]["accepted"] == 1
    assert body["summary"]["quarantined"] == 1
    assert body["summary"]["status"] == "partially_processed"


# ==============================================================================
# 3. Missing fields (422 + ErrorResponse)
# ==============================================================================
def test_missing_batch_fields_returns_structured_422() -> None:
    response = client.post("/v1/quality/batches", json={})

    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "validation_error"
    fields = {item["field"] for item in body["details"]}
    assert "batch_id" in fields
    assert "records" in fields


def test_empty_batch_id_returns_structured_422() -> None:
    response = client.post(
        "/v1/quality/batches",
        json={"batch_id": "", "records": []},
    )

    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "validation_error"
    assert body["details"][0]["field"] == "batch_id"


def test_missing_required_record_fields_returns_structured_422() -> None:
    # A row missing timestamp, machine_id, and operating_mode
    response = client.post(
        "/v1/quality/batches",
        json={"batch_id": "missing-keys", "records": [{"temperature": 57.0}]},
    )

    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "validation_error"
    fields = {item["field"] for item in body["details"]}
    assert "records.0.timestamp" in fields
    assert "records.0.machine_id" in fields
    assert "records.0.operating_mode" in fields


# ==============================================================================
# 4. Invalid values and bad payloads (422 + ErrorResponse)
# ==============================================================================
def test_wrong_field_type_returns_structured_422() -> None:
    bad_row = make_record_payload(temperature="hot")
    response = client.post(
        "/v1/quality/batches",
        json={"batch_id": "bad-type", "records": [bad_row]},
    )

    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "validation_error"
    assert body["details"][0]["field"] == "records.0.temperature"


def test_extra_unknown_field_returns_structured_422() -> None:
    bad_row = make_record_payload(unknown_col=123)
    response = client.post(
        "/v1/quality/batches",
        json={"batch_id": "extra-field", "records": [bad_row]},
    )

    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "validation_error"
    assert body["details"][0]["field"] == "records.0.unknown_col"


def test_broken_json_body_returns_structured_422() -> None:
    response = client.post(
        "/v1/quality/batches",
        content="{not valid json",
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "validation_error"
    assert len(body["details"]) >= 1


# ==============================================================================
# 5. Other HTTP errors and API contract
# ==============================================================================
def test_unknown_route_and_wrong_method_return_structured_errors() -> None:
    not_found = client.get("/v1/does-not-exist")
    assert not_found.status_code == 404
    assert not_found.json() == {
        "code": "not_found",
        "message": "Not Found",
        "details": [],
    }

    wrong_method = client.get("/v1/quality/batches")
    assert wrong_method.status_code == 405
    assert wrong_method.json()["code"] == "http_error"
    assert wrong_method.json()["details"] == []


def test_out_of_order_batch_returns_409_and_changes_nothing() -> None:
    first = client.post(
        "/v1/quality/batches",
        json={
            "batch_id": "in-order",
            "records": [make_record_payload(timestamp="2012-01-14 10:00:00")],
        },
    )
    assert first.status_code == 200
    before = monitoring.snapshot()

    late = client.post(
        "/v1/quality/batches",
        json={
            "batch_id": "out-of-order",
            "records": [make_record_payload(timestamp="2012-01-14 09:00:00")],
        },
    )

    assert late.status_code == 409
    body = late.json()
    assert body["code"] == "out_of_order_batch"
    assert "2012-01-14 10:00:00" in body["message"]
    assert body["details"][0]["field"] == "records"
    # A refused batch is not counted, and the service stays ready.
    assert monitoring.snapshot() == before
    assert client.get("/ready").json()["status"] == "ready"


def test_in_order_batch_is_accepted_after_an_out_of_order_one() -> None:
    for batch_id, timestamp, expected in (
        ("first", "2012-01-14 10:00:00", 200),
        ("too-early", "2012-01-14 09:00:00", 409),
        ("next", "2012-01-14 11:00:00", 200),
    ):
        response = client.post(
            "/v1/quality/batches",
            json={"batch_id": batch_id, "records": [make_record_payload(timestamp=timestamp)]},
        )
        assert response.status_code == expected, batch_id


def test_out_of_order_check_ignores_unparseable_timestamps() -> None:
    client.post(
        "/v1/quality/batches",
        json={
            "batch_id": "first",
            "records": [make_record_payload(timestamp="2012-01-14 10:00:00")],
        },
    )

    response = client.post(
        "/v1/quality/batches",
        json={
            "batch_id": "broken-date",
            "records": [
                make_record_payload(timestamp="not-a-date"),
                make_record_payload(timestamp="2012-01-14 11:00:00", machine_id="M002"),
            ],
        },
    )

    assert response.status_code == 200
    assert response.json()["summary"]["quarantined"] == 1


def test_openapi_documents_the_409_response() -> None:
    responses = client.get("/openapi.json").json()["paths"]["/v1/quality/batches"]["post"][
        "responses"
    ]
    assert "409" in responses


def test_legacy_routes_work_but_are_hidden_from_openapi_docs() -> None:
    legacy_model = client.get("/model")
    assert legacy_model.status_code == 200

    legacy_batch = client.post(
        "/quality/batches",
        json={"batch_id": "legacy-1", "records": [make_record_payload()]},
    )
    assert legacy_batch.status_code == 200

    openapi_paths = client.get("/openapi.json").json()["paths"]
    assert "/v1/model" in openapi_paths
    assert "/v1/quality/batches" in openapi_paths
    assert "/model" not in openapi_paths
    assert "/quality/batches" not in openapi_paths
