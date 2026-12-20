"""API FastAPI de SmartEnergy Monitor.

Lancement : uvicorn backend.main:app --reload
Documentation interactive : http://localhost:8000/docs
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware

from backend.config import get_settings
from backend.model_service import ModelService
from backend.repository import SnowflakeRepository
from backend.schemas import (
    HealthResponse,
    PredictRequest,
    PredictResponse,
)

logger = logging.getLogger("smartenergy.api")


# --- conversion des résultats --------------------------------------------


def to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """DataFrame -> JSON (Decimal Snowflake en float, NaN en null, dates ISO)."""

    if df.empty:
        return []
    df = df.copy()
    for column in df.columns:
        if df[column].dtype == object and df[column].map(
            lambda v: isinstance(v, Decimal)
        ).any():
            df[column] = df[column].astype(float)
    return json.loads(df.to_json(orient="records", date_format="iso"))


# --- dépendances (remplaçables dans les tests) ----------------------------


def get_repository(request: Request) -> SnowflakeRepository:
    return request.app.state.repository


def get_model_service(request: Request) -> ModelService:
    return request.app.state.model_service


def _snowflake_call(func, *args, **kwargs) -> pd.DataFrame:
    try:
        return func(*args, **kwargs)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Erreur Snowflake")
        raise HTTPException(
            status_code=503, detail=f"Snowflake indisponible : {exc}"
        ) from exc


# --- application -----------------------------------------------------------


def create_app(
    repository: SnowflakeRepository | None = None,
    model_service: ModelService | None = None,
    preload_model: bool | None = None,
) -> FastAPI:
    settings = get_settings()
    repository = repository or SnowflakeRepository(settings)
    model_service = model_service or ModelService(settings)

    if preload_model is None:
        preload_model = os.getenv("PRELOAD_MODEL", "true").lower() == "true"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if preload_model:
            try:
                model_service.get_artifact()
                logger.info("Modèle chargé : %s", settings.model_path)
            except Exception as exc:
                # L'API reste utilisable pour la consultation des résultats.
                logger.error("Modèle non chargé : %s", exc)
        yield

    app = FastAPI(
        title="SmartEnergy Monitor API",
        description=(
            "Consultation de la consommation (couche Gold), de l'historique des "
            "anomalies détectées et prédictions avec le modèle final."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.repository = repository
    app.state.model_service = model_service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=os.getenv("API_CORS_ORIGINS", "*").split(","),
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    # --- santé -------------------------------------------------------------

    @app.get("/health", response_model=HealthResponse, tags=["Système"])
    def health(
        check_snowflake: bool = Query(False, description="Tester aussi la connexion Snowflake."),
        repo: SnowflakeRepository = Depends(get_repository),
        service: ModelService = Depends(get_model_service),
    ):
        snowflake_status = "not_checked"
        if check_snowflake:
            try:
                repo.ping()
                snowflake_status = "ok"
            except Exception as exc:
                snowflake_status = f"error: {exc}"

        ok = service.is_loaded and snowflake_status in {"ok", "not_checked"}
        return HealthResponse(
            status="ok" if ok else "degraded",
            model_loaded=service.is_loaded,
            model_error=service.load_error,
            snowflake=snowflake_status,
        )

    # --- modèle ------------------------------------------------------------

    @app.get("/model/info", tags=["Modèle"])
    def model_info(service: ModelService = Depends(get_model_service)):
        """Métadonnées du modèle final (manifest MLflow du Membre 2)."""
        try:
            manifest = service.manifest()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        manifest["loaded"] = service.is_loaded
        return manifest

    @app.get("/model/experiments", tags=["Modèle"])
    def model_experiments(
        stage: str | None = Query(
            None,
            description="baseline_comparison, robustness, optimization, sensitivity, final_evaluation…",
        ),
        service: ModelService = Depends(get_model_service),
    ):
        """Comparaison des runs MLflow (Isolation Forest, LOF, Z-score)."""
        try:
            return to_records(service.experiments(stage))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/predict", response_model=PredictResponse, tags=["Modèle"])
    def predict(
        payload: PredictRequest,
        service: ModelService = Depends(get_model_service),
    ):
        """Score d'anomalie pour une ou plusieurs fenêtres de 10 minutes."""
        records = [obs.model_dump() for obs in payload.observations]
        try:
            results = service.predict(records)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except (FileNotFoundError, TypeError) as exc:
            raise HTTPException(status_code=503, detail=f"Modèle indisponible : {exc}") from exc

        artifact = service.get_artifact()
        predictions = to_records(
            results[
                [
                    "WINDOW_START",
                    "ANOMALY_SCORE",
                    "IS_ANOMALY",
                    "ANOMALY_THRESHOLD",
                    "MODEL_NAME",
                    "MODEL_VERSION",
                ]
            ]
        )
        return PredictResponse(
            model_name=artifact["model_name"],
            model_version=artifact["model_version"],
            threshold=float(artifact["threshold"]),
            n_observations=len(predictions),
            n_anomalies=int(results["IS_ANOMALY"].sum()),
            predictions=predictions,
        )

    # --- données Snowflake ------------------------------------------------

    @app.get("/consumption", tags=["Données"])
    def consumption(
        start: datetime | None = None,
        end: datetime | None = None,
        granularity: Literal["10min", "hour", "day"] = "hour",
        limit: int = Query(10000, ge=1),
        repo: SnowflakeRepository = Depends(get_repository),
    ):
        """Consommation électrique issue de la table Gold."""
        return to_records(
            _snowflake_call(repo.get_consumption, start, end, granularity, limit)
        )

    @app.get("/anomalies", tags=["Anomalies"])
    def anomalies(
        start: datetime | None = None,
        end: datetime | None = None,
        data_split: Literal["validation", "test", "production"] | None = None,
        model_version: str | None = None,
        only_anomalies: bool = False,
        limit: int = Query(10000, ge=1),
        repo: SnowflakeRepository = Depends(get_repository),
    ):
        """Historique des détections enregistré dans Snowflake."""
        return to_records(
            _snowflake_call(
                repo.get_anomalies,
                start,
                end,
                data_split,
                model_version,
                only_anomalies,
                limit,
            )
        )

    @app.get("/anomalies/summary", tags=["Anomalies"])
    def anomalies_summary(repo: SnowflakeRepository = Depends(get_repository)):
        """Volume et taux d'alerte par split et par version du modèle."""
        return to_records(_snowflake_call(repo.get_anomaly_summary))

    @app.get("/anomalies/daily", tags=["Anomalies"])
    def anomalies_daily(
        start: datetime | None = None,
        end: datetime | None = None,
        repo: SnowflakeRepository = Depends(get_repository),
    ):
        """Nombre d'anomalies par jour."""
        return to_records(_snowflake_call(repo.get_daily_anomalies, start, end))

    return app


app = create_app()
