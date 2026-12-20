"""Chargement du modèle final (Membre 2) et prédictions à la demande."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from backend.config import Settings


def _default_loader(path: Path) -> dict:
    # Réutilise la validation du Membre 2 (structure, seuil, version scikit-learn).
    from ml.src.predict import load_model

    return load_model(path)


def _default_predictor(data: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    from ml.src.predict import predict_anomalies

    return predict_anomalies(data, artifact)


class ModelService:
    """Charge l'artefact une seule fois (au premier appel) et le garde en mémoire."""

    def __init__(
        self,
        settings: Settings,
        loader: Callable[[Path], dict] | None = None,
        predictor: Callable[[pd.DataFrame, dict], pd.DataFrame] | None = None,
    ):
        self.settings = settings
        self._loader = loader or _default_loader
        self._predictor = predictor or _default_predictor
        self._artifact: dict | None = None
        self._lock = threading.Lock()
        self.load_error: str | None = None

    # --- artefact ---------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._artifact is not None

    def get_artifact(self) -> dict:
        if self._artifact is None:
            with self._lock:
                if self._artifact is None:
                    try:
                        self._artifact = self._loader(self.settings.model_path)
                        self.load_error = None
                    except Exception as exc:  # remonté tel quel à l'API
                        self.load_error = str(exc)
                        raise
        return self._artifact

    def manifest(self) -> dict[str, Any]:
        path = self.settings.manifest_path
        if not path.is_file():
            raise FileNotFoundError(f"Manifest introuvable : {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    @property
    def features(self) -> list[str]:
        if self._artifact is not None:
            return list(self._artifact["features"])
        return list(self.manifest()["features"])

    # --- prédiction -------------------------------------------------------

    def predict(self, records: list[dict[str, Any]]) -> pd.DataFrame:
        if not records:
            raise ValueError("Aucune observation à analyser.")
        if len(records) > self.settings.max_predict_rows:
            raise ValueError(
                f"Trop d'observations ({len(records)} > {self.settings.max_predict_rows})."
            )

        artifact = self.get_artifact()
        data = pd.DataFrame.from_records(records)
        return self._predictor(data, artifact)

    # --- expériences MLflow ----------------------------------------------

    def experiments(self, stage: str | None = None) -> pd.DataFrame:
        """Runs MLflow exportés par le Membre 2 (ml/reports/mlflow_experiments.csv)."""

        path = self.settings.experiments_path
        if not path.is_file():
            raise FileNotFoundError(f"Export MLflow introuvable : {path}")

        runs = pd.read_csv(path)
        runs = runs.rename(
            columns={"tags.mlflow.runName": "run_name", "tags.stage": "stage"}
        )
        if stage is not None:
            runs = runs[runs["stage"] == stage]

        keep = [
            "run_id",
            "run_name",
            "stage",
            "start_time",
            "metrics.precision",
            "metrics.recall",
            "metrics.f1_score",
            "metrics.roc_auc",
            "metrics.average_precision",
            "metrics.predicted_anomaly_rate",
            "metrics.anomaly_threshold",
            "metrics.training_time",
            "metrics.inference_time",
            "metrics.precision_mean",
            "metrics.recall_mean",
            "metrics.f1_score_mean",
            "metrics.roc_auc_mean",
            "params.feature_config",
        ]
        runs = runs[[c for c in keep if c in runs.columns]]
        runs.columns = [c.split(".", 1)[-1] for c in runs.columns]
        return runs
