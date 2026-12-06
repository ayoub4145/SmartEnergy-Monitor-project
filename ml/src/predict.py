from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn


DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "anomaly_pipeline.joblib"
)

REQUIRED_ARTIFACT_KEYS = {
    "model",
    "model_name",
    "model_version",
    "features",
    "threshold",
    "sklearn_version"
}


def validate_artifact(artifact: dict) -> None:
    """Vérifie la structure et la compatibilité de l'artefact."""

    if not isinstance(artifact, dict):
        raise TypeError("L'artefact doit être un dictionnaire.")

    missing_keys = REQUIRED_ARTIFACT_KEYS - artifact.keys()

    if missing_keys:
        raise ValueError(
            f"Métadonnées manquantes : {sorted(missing_keys)}"
        )

    if artifact["sklearn_version"] != sklearn.__version__:
        raise ValueError(
            "Version Scikit-learn incompatible : "
            f"attendue {artifact['sklearn_version']}, "
            f"installée {sklearn.__version__}."
        )

    features = artifact["features"]

    if (
        not isinstance(features, list)
        or not features
        or not all(
            isinstance(f, str) and f.strip()
            for f in features
        )
        or len(features) != len(set(features))
    ):
        raise ValueError("Liste de variables invalide.")

    threshold = artifact["threshold"]

    if (
        isinstance(threshold, (bool, np.bool_))
        or not isinstance(
            threshold,
            (int, float, np.integer, np.floating)
        )
        or not np.isfinite(threshold)
    ):
        raise ValueError("Seuil de détection invalide.")

    for key in ["model_name", "model_version"]:
        if (
            not isinstance(artifact[key], str)
            or not artifact[key].strip()
        ):
            raise ValueError(f"Métadonnée invalide : {key}")

    if not callable(
        getattr(artifact["model"], "score_samples", None)
    ):
        raise ValueError("Modèle incompatible avec la prédiction.")


def load_model(
    model_path: str | Path = DEFAULT_MODEL_PATH
) -> dict:
    """Charge et valide un artefact provenant d'une source fiable."""

    model_path = Path(model_path)

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Modèle introuvable : {model_path}"
        )

    artifact = joblib.load(model_path)

    validate_artifact(artifact)

    return artifact


def predict_anomalies(
    data: pd.DataFrame,
    artifact: dict
) -> pd.DataFrame:
    """Calcule les scores avec le seuil calibré du modèle."""

    validate_artifact(artifact)

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Les données doivent être un DataFrame.")

    if data.empty:
        raise ValueError("Aucune observation à analyser.")

    if not data.columns.is_unique:
        raise ValueError("Colonnes dupliquées.")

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

    try:
        X = data[features].astype(float)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            "Les variables doivent être numériques."
        ) from exc

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError(
            "Les données contiennent des valeurs non finies."
        )

    scores = -np.asarray(
        model.score_samples(X),
        dtype=float
    )

    if scores.shape != (len(data),):
        raise ValueError("Dimensions des scores invalides.")

    if not np.isfinite(scores).all():
        raise ValueError("Scores de prédiction non finis.")

    predictions = (scores > threshold).astype(int)

    results = data.copy()

    results["ANOMALY_SCORE"] = scores
    results["IS_ANOMALY"] = predictions
    results["ANOMALY_THRESHOLD"] = threshold
    results["MODEL_NAME"] = artifact["model_name"]
    results["MODEL_VERSION"] = artifact["model_version"]

    return results