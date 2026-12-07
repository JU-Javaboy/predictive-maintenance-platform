"""Contract tests for the OpenAPI document rendered by Swagger UI."""

from c1_sensor_quality.main import app
from fastapi.testclient import TestClient

client = TestClient(app)


def _openapi() -> dict[str, object]:
    return client.get("/openapi.json").json()


def test_application_metadata_is_documented() -> None:
    info = _openapi()["info"]

    assert info["title"] == "Sensor Quality Service"
    assert info["summary"]
    assert "data-quality stage" in info["description"]


def test_tags_are_described() -> None:
    tags = _openapi()["tags"]

    assert {tag["name"] for tag in tags} == {"quality", "operations"}
    assert all(tag.get("description") for tag in tags)


def test_every_operation_documents_summary_description_and_errors() -> None:
    paths = _openapi()["paths"]

    for path, operations in paths.items():
        for method, operation in operations.items():
            label = f"{method.upper()} {path}"
            assert operation["summary"], f"{label} has no summary"
            assert operation["description"], f"{label} has no description"
            assert "200" in operation["responses"], f"{label} does not document 200"
            assert "500" in operation["responses"], f"{label} does not document 500"
