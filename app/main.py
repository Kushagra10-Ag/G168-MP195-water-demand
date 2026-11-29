
"""Prediction service (owner: Ayush)."""

import os
import time
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.logging_config import get_logger


MODEL_PATH = os.environ.get("MODEL_PATH", "models/model.joblib")

FEATURES = [
    "flats_occupied",
    "temp_c",
    "garden_area_m2",
    "tank_level_morning_pct",
    "leak_complaints",
    "supply_hours",
    "supply_source",
    "tower",
]

logger = get_logger()


def load_model_if_present():
    """Load the trained model if the model file exists."""

    if os.path.exists(MODEL_PATH):
        logger.info(
            "model loaded",
            extra={"fields": {"path": MODEL_PATH}}
        )
        return joblib.load(MODEL_PATH)

    logger.error(
        "model file not found",
        extra={"fields": {"path": MODEL_PATH}}
    )

    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model when the application starts."""

    app.state.model = load_model_if_present()
    yield


app = FastAPI(
    title="MP195 water demand",
    lifespan=lifespan
)

app.state.model = None


class PredictRequest(BaseModel):
    """
    The client's two validation rules live here,
    so invalid requests never reach the model.
    """

    flats_occupied: float
    temp_c: float = Field(..., le=75)  # Rule 1: Above 75 is impossible
    garden_area_m2: float = Field(..., ge=0)  # Rule 2: Below 0 is invalid

    tank_level_morning_pct: float
    leak_complaints: float
    supply_hours: float

    supply_source: str
    tower: str


@app.get("/health")
def health():
    """Check application and model health."""

    return {
        "status": "ok",
        "model_loaded": app.state.model is not None
    }


@app.post("/predict")
def predict(request: PredictRequest):
    """Generate a water demand prediction."""

    # Load model if it was not loaded during startup.
    if app.state.model is None:
        app.state.model = load_model_if_present()

    # Return an error if the model is unavailable.
    if app.state.model is None:
        raise HTTPException(
            status_code=503,
            detail="model not available"
        )

    # Convert request data into a DataFrame.
    fields = request.model_dump()
    row = pd.DataFrame([fields])[FEATURES]

    # Measure prediction latency.
    started = time.perf_counter()

    value = float(app.state.model.predict(row)[0])

    latency_ms = round(
        (time.perf_counter() - started) * 1000,
        2
    )

    # Log prediction details.
    logger.info(
        "prediction",
        extra={
            "fields": {
                "prediction": round(value, 2),
                "latency_ms": latency_ms,
                **fields
            }
        }
    )

    return {
        "prediction": value
    }
