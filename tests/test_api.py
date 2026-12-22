from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["service"] == "FleetSense Prediction Service"


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_zones_endpoint():
    response = client.get("/zones")
    assert response.status_code == 200
    assert response.json()["total_zones"] == 262


def test_forecast_endpoint():
    response = client.post("/forecast", json={
        "zone_id": 132,
        "forecast_start": "2026-01-01",
        "holiday_dates": ["2026-01-01"],
        "floating_holiday_dates": [],
    })
    assert response.status_code == 200
    data = response.json()
    assert data["hourly_record_count"] == 168
    assert data["four_hour_shift_count"] == 42
    assert data["prediction_interval_status"] == "Calibrated"


def test_forecast_invalid_zone():
    response = client.post("/forecast", json={
        "zone_id": 9999,
        "forecast_start": "2026-01-01",
        "holiday_dates": [],
        "floating_holiday_dates": [],
    })
    assert response.status_code == 404


def test_forecast_invalid_input():
    response = client.post("/forecast", json={
        "zone_id": "invalid",
        "forecast_start": "2026-01-01",
    })
    assert response.status_code == 422
