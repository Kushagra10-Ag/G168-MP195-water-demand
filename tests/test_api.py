
import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient

from app.main import app
from mp195.modeling import FEATURES, TARGET, build_pipeline


VALID = {
    "flats_occupied": 200,
    "temp_c": 31.5,
    "garden_area_m2": 800,
    "tank_level_morning_pct": 60,
    "leak_complaints": 3,
    "supply_hours": 8,
    "supply_source": "municipal",
    "tower": "Tower A",
}


@pytest.fixture()
def client():
    """Create a test client with a trained dummy model."""

    rng = np.random.default_rng(1)
    n = 40

    df = pd.DataFrame({
        "flats_occupied": rng.integers(50, 300, n),
        "temp_c": rng.uniform(15, 40, n),
        "garden_area_m2": rng.uniform(0, 2000, n),
        "tank_level_morning_pct": rng.integers(10, 100, n),
        "leak_complaints": rng.integers(0, 10, n),
        "supply_hours": rng.uniform(2, 12, n),
        "supply_source": rng.choice(
            ["municipal", "borewell", "tanker"], n
        ),
        "tower": rng.choice(
            ["Tower A", "Tower B", "Tower C"], n
        ),
    })

    # Generate the target variable.
    df[TARGET] = df["flats_occupied"] * 150.0

    # Build and train the Ridge regression pipeline.
    app.state.model = build_pipeline("ridge").fit(
        df[FEATURES],
        df[TARGET]
    )

    return TestClient(app)


def test_health_returns_ok(client):
    """Test whether the health endpoint returns OK."""

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_returns_a_number(client):
    """Test whether the prediction endpoint returns a number."""

    response = client.post("/predict", json=VALID)

    assert response.status_code == 200
    assert isinstance(response.json()["prediction"], float)


def test_temperature_above_75_is_rejected(client):
    """Temperature above 75 should be rejected."""

    # Temperature above 75 should return 422.
    response = client.post(
        "/predict",
        json={**VALID, "temp_c": 80}
    )
    assert response.status_code == 422

    # Temperature equal to 75 should be accepted.
    response = client.post(
        "/predict",
        json={**VALID, "temp_c": 75}
    )
    assert response.status_code == 200


def test_negative_garden_area_is_rejected(client):
    """Negative garden area should be rejected."""

    # Negative garden area should return 422.
    response = client.post(
        "/predict",
        json={**VALID, "garden_area_m2": -1}
    )
    assert response.status_code == 422

    # Zero garden area should be accepted.
    response = client.post(
        "/predict",
        json={**VALID, "garden_area_m2": 0}
    )
    assert response.status_code == 200


def test_missing_field_is_rejected(client):
    """Missing required fields should return 422."""

    bad = {
        key: value
        for key, value in VALID.items()
        if key != "tower"
    }

    response = client.post("/predict", json=bad)

    assert response.status_code == 422
