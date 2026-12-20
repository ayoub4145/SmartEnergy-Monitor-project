"""Schémas d'entrée et de sortie de l'API."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class Observation(BaseModel):
    """Une fenêtre de 10 minutes, avec les variables utilisées par le modèle."""

    model_config = ConfigDict(extra="forbid")

    WINDOW_START: datetime | None = None
    AVG_ACTIVE_POWER: float
    MAX_ACTIVE_POWER: float
    MIN_ACTIVE_POWER: float
    STD_ACTIVE_POWER: float = Field(ge=0)
    AVG_REACTIVE_POWER: float
    AVG_VOLTAGE: float
    AVG_INTENSITY: float
    AVG_SUB_METERING_1: float
    AVG_SUB_METERING_2: float
    AVG_SUB_METERING_3: float


class PredictRequest(BaseModel):
    observations: list[Observation] = Field(min_length=1)


class Prediction(BaseModel):
    WINDOW_START: datetime | None = None
    ANOMALY_SCORE: float
    IS_ANOMALY: bool
    ANOMALY_THRESHOLD: float
    MODEL_NAME: str
    MODEL_VERSION: str


class PredictResponse(BaseModel):
    model_name: str
    model_version: str
    threshold: float
    n_observations: int
    n_anomalies: int
    predictions: list[Prediction]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_error: str | None = None
    snowflake: str
