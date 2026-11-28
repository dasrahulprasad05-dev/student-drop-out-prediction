"""Validation and model-response checks for the dropout API."""

from pathlib import Path
import sys

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent))
from main import app  # noqa: E402

client = TestClient(app)

SAMPLE = {
    "gpa_semester_1": 2.6,
    "gpa_semester_2": 2.0,
    "units_passed": 10,
    "units_failed": 3,
    "attendance_rate": 72,
    "assignments_submitted_rate": 68,
    "missed_deadlines": 4,
    "library_visits_per_month": 2,
}


def test_health_and_model_metadata():
    assert client.get("/").json()["input_count"] == 8
    info = client.get("/model-info").json()
    assert info["best_model"]
    assert info["test_rows"] > 0


def test_prediction_returns_valid_probability():
    response = client.post("/predict", json=SAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["dropout_probability"] <= 1
    assert body["risk_band"] in {"Lower estimate", "Moderate estimate", "Higher estimate"}
    assert isinstance(body["predicted_dropout"], bool)


def test_invalid_ranges_and_missing_fields_are_rejected():
    assert client.post("/predict", json={**SAMPLE, "gpa_semester_1": 4.5}).status_code == 422
    incomplete = {key: value for key, value in SAMPLE.items() if key != "attendance_rate"}
    assert client.post("/predict", json=incomplete).status_code == 422


def test_passed_and_failed_units_cannot_exceed_dataset_limit():
    impossible = {**SAMPLE, "units_passed": 24, "units_failed": 17}
    assert client.post("/predict", json=impossible).status_code == 422
