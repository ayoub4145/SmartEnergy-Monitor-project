from pathlib import Path

import joblib
import numpy as np
import pandas as pd


DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "anomaly_pipeline.joblib"
)


def load_model(
    model_path: str | Path = DEFAULT_MODEL_PATH
) -> dict:
    """Charge l'artefact du modèle entraîné."""

    model_path = Path(model_path)

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Modèle introuvable : {model_path}"
        )

    return joblib.load(model_path)


def predict_anomalies(
    data: pd.DataFrame,
    artifact: dict
) -> pd.DataFrame:
    """Calcule les scores et détecte les anomalies."""

    features = artifact["features"]
    model = artifact["model"]
    threshold = artifact["threshold"]

    missing_features = [
        feature
        for feature in features
        if feature not in data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Variables manquantes : {missing_features}"
        )

    if data.empty:
        raise ValueError("Aucune observation à analyser.")

    X = data[features].astype(float)

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError(
            "Les données contiennent des valeurs non finies."
        )

    scores = -model.score_samples(X)

    predictions = (scores > threshold).astype(int)

    results = data.copy()

    results["ANOMALY_SCORE"] = scores
    results["IS_ANOMALY"] = predictions
    results["ANOMALY_THRESHOLD"] = threshold
    results["MODEL_VERSION"] = artifact["model_version"]

    return results