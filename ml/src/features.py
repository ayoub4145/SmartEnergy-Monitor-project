import pandas as pd
import numpy as np


# Configuration électrique complète
FULL_FEATURES = [
    "AVG_ACTIVE_POWER",
    "MAX_ACTIVE_POWER",
    "MIN_ACTIVE_POWER",
    "STD_ACTIVE_POWER",
    "AVG_REACTIVE_POWER",
    "AVG_VOLTAGE",
    "AVG_INTENSITY",
    "AVG_SUB_METERING_1",
    "AVG_SUB_METERING_2",
    "AVG_SUB_METERING_3"
]

# Configuration électrique réduite
REDUCED_FEATURES = [
    "AVG_ACTIVE_POWER",
    "STD_ACTIVE_POWER",
    "AVG_REACTIVE_POWER",
    "AVG_VOLTAGE",
    "AVG_SUB_METERING_1",
    "AVG_SUB_METERING_2",
    "AVG_SUB_METERING_3"
]

# Variables temporelles
TEMPORAL_FEATURES = [
    "HOUR_SIN",
    "HOUR_COS",
    "MONTH_SIN",
    "MONTH_COS",
    "IS_WEEKEND"
]

# Configurations expérimentales
FEATURE_CONFIGS = {
    "full": FULL_FEATURES,
    "reduced": REDUCED_FEATURES,
    "full_temporal": FULL_FEATURES + TEMPORAL_FEATURES,
    "reduced_temporal": REDUCED_FEATURES + TEMPORAL_FEATURES
}

def add_temporal_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Ajoute les variables temporelles à partir
    de la colonne WINDOW_START.

    Les cycles journalier et annuel sont représentés
    par un encodage sinus et cosinus.
    """

    data = data.copy()

    timestamps = pd.to_datetime(data["WINDOW_START"])

    # Heure décimale
    hour = timestamps.dt.hour + timestamps.dt.minute / 60

    # Mois de l'année
    month = timestamps.dt.month - 1

    # Encodage cyclique de l'heure
    data["HOUR_SIN"] = np.sin(2 * np.pi * hour / 24)
    data["HOUR_COS"] = np.cos(2 * np.pi * hour / 24)

    # Encodage cyclique du mois
    data["MONTH_SIN"] = np.sin(2 * np.pi * month / 12)
    data["MONTH_COS"] = np.cos(2 * np.pi * month / 12)

    # Identification du week-end
    data["IS_WEEKEND"] = (
        timestamps.dt.day_of_week >= 5
    ).astype(int)

    return data

def get_feature_columns(config_name: str) -> list[str]:
    """
    Retourne les variables associées à une
    configuration expérimentale.
    """

    if config_name not in FEATURE_CONFIGS:
        raise ValueError(
            f"Configuration inconnue : {config_name}. "
            f"Configurations disponibles : {list(FEATURE_CONFIGS)}"
        )

    return FEATURE_CONFIGS[config_name].copy()