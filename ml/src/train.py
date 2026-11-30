from time import perf_counter

import pandas as pd
import numpy as np

from ml.src.models import build_model
from ml.src.features import get_feature_columns


def train_model(
    data,
    model_name,
    config_name="full",
    contamination=0.01,
    random_state=42,
    **model_params
):
    """Construit et entraîne un modèle de détection."""

    features = get_feature_columns(config_name)

    X_train = data[features]

    model = build_model(
        model_name=model_name,
        features=features,
        contamination=contamination,
        random_state=random_state,
        **model_params
    )

    start_time = perf_counter()

    model.fit(X_train)

    training_time = perf_counter() - start_time

    return model, training_time


def generate_predictions(
    model,
    data,
    config_name="full"
):
    """Génère les scores et labels sur de nouvelles données."""

    features = get_feature_columns(config_name)

    X = data[features]

    # Convention commune : score élevé = observation atypique
    scores = -model.score_samples(X)

    # Convention du projet : 1 = anomalie, 0 = normal
    labels = (model.predict(X) == -1).astype(int)

    results = pd.DataFrame({
        "WINDOW_START": data["WINDOW_START"].to_numpy(),
        "ANOMALY_SCORE": scores,
        "IS_ANOMALY": labels
    }, index=data.index)

    return results


def get_anomaly_threshold(model):
    """Retourne le seuil dans la convention du projet."""

    if hasattr(model, "named_steps"):
        return float(-model.named_steps["model"].offset_)

    return float(-model.offset_)