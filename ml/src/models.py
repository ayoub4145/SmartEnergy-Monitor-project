import numpy as np

from sklearn.base import BaseEstimator, OutlierMixin
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from ml.src.features import TEMPORAL_FEATURES


class ZScoreDetector(OutlierMixin, BaseEstimator):
    """Détecteur d'anomalies basé sur le Z-score maximal absolu."""

    def __init__(self, contamination=0.01):
        self.contamination = contamination

    def fit(self, X, y=None):
        """Apprend les statistiques et calibre le seuil."""

        if not 0 < self.contamination <= 0.5:
            raise ValueError("Contamination invalide.")

        self.scaler_ = StandardScaler()
        Z = self.scaler_.fit_transform(X)

        scores = np.abs(Z).max(axis=1)

        self.threshold_ = np.quantile(
            scores,
            1 - self.contamination
        )

        self.offset_ = -self.threshold_

        return self

    def score_samples(self, X):
        """Retourne les scores selon la convention scikit-learn."""

        check_is_fitted(self, ["scaler_", "threshold_"])

        Z = self.scaler_.transform(X)

        return -np.abs(Z).max(axis=1)

    def decision_function(self, X):
        """Calcule les scores relatifs au seuil."""

        return self.score_samples(X) - self.offset_

    def predict(self, X):
        """Retourne -1 pour une anomalie et 1 sinon."""

        return np.where(
            self.decision_function(X) < 0,
            -1,
            1
        )


def build_model(
    model_name,
    features,
    contamination=0.01,
    random_state=42,
    **model_params
):
    """Construit un modèle de détection d'anomalies."""

    if model_name == "isolation_forest":

        params = {
            "n_estimators": 100,
            "max_samples": 256,
            "max_features": 1.0,
            "contamination": contamination,
            "random_state": random_state,
            "n_jobs": -1
        }

        params.update(model_params)

        return IsolationForest(**params)

    elif model_name == "lof":

        electrical_features = [
            feature for feature in features
            if feature not in TEMPORAL_FEATURES
        ]

        temporal_features = [
            feature for feature in features
            if feature in TEMPORAL_FEATURES
        ]

        preprocessor = ColumnTransformer([
            (
                "electrical",
                StandardScaler(),
                electrical_features
            ),
            (
                "temporal",
                "passthrough",
                temporal_features
            )
        ])

        params = {
            "n_neighbors": 20,
            "contamination": contamination,
            "metric": "euclidean",
            "algorithm": "auto",
            "n_jobs": -1
        }

        params.update(model_params)
        params["novelty"] = True

        return Pipeline([
            ("preprocessor", preprocessor),
            ("model", LocalOutlierFactor(**params))
        ])

    elif model_name == "zscore":

        if any(f in TEMPORAL_FEATURES for f in features):
            raise ValueError(
                "Le Z-score utilise uniquement "
                "les variables électriques."
            )

        return ZScoreDetector(
            contamination=contamination,
            **model_params
        )

    else:
        raise ValueError(
            f"Modèle inconnu : {model_name}"
        )