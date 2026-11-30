import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


def evaluate_model(y_true, y_pred, y_scores):
    """Calcule les métriques de détection d'anomalies."""

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    return {
        "precision": float(
            precision_score(
                y_true, y_pred, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true, y_pred, zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                y_true, y_pred, zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_true, y_scores)
        ),
        "average_precision": float(
            average_precision_score(y_true, y_scores)
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "predicted_anomaly_rate": float(
            np.mean(y_pred)
        )
    }


def evaluate_by_anomaly_type(data, predictions):
    """Calcule le rappel pour chaque type d'anomalie."""

    results = pd.DataFrame({
        "ANOMALY_TYPE": data["ANOMALY_TYPE"].to_numpy(),
        "TRUE_LABEL": data["TRUE_LABEL"].to_numpy(),
        "IS_ANOMALY": np.asarray(predictions)
    })

    anomalies = results[results["TRUE_LABEL"] == 1]

    summary = anomalies.groupby("ANOMALY_TYPE").agg(
        Injected=("TRUE_LABEL", "size"),
        Detected=("IS_ANOMALY", "sum")
    )

    summary["Recall"] = (
        summary["Detected"] / summary["Injected"]
    )

    return summary

def predict_at_alert_rate(
    scores,
    alert_rate=0.01
):
    """Sélectionne les observations les plus atypiques
    selon un budget d'alertes commun."""

    if not 0 < alert_rate < 1:
        raise ValueError("Taux d'alertes invalide.")

    scores = np.asarray(scores, dtype=float)

    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Scores invalides.")

    n_alerts = int(len(scores) * alert_rate)

    predictions = np.zeros(len(scores), dtype=int)

    if n_alerts > 0:

        indices = np.argsort(
            -scores,
            kind="stable"
        )[:n_alerts]

        predictions[indices] = 1

    return predictions