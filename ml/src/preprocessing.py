import pandas as pd


def filter_complete_windows(data: pd.DataFrame) -> pd.DataFrame:
    """
    Conserve uniquement les fenêtres contenant
    dix mesures enregistrées et dix mesures valides.
    """

    filtered_data = data[
        (data["TOTAL_MEASUREMENTS"] == 10) &
        (data["VALID_ACTIVE_POWER_MEASUREMENTS"] == 10)
    ].copy()

    return filtered_data.reset_index(drop=True)

def chronological_split(
    data: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Divise les données en trois ensembles
    en respectant leur ordre chronologique.
    """

    # Validation des proportions
    if not (
        0 < train_ratio < 1
        and 0 < val_ratio < 1
        and train_ratio + val_ratio < 1
    ):
        raise ValueError("Proportions de séparation invalides.")

    # Tri chronologique
    data = data.sort_values("WINDOW_START").reset_index(drop=True)

    # Calcul des indices
    n_samples = len(data)

    train_end = int(n_samples * train_ratio)
    val_end = int(n_samples * (train_ratio + val_ratio))

    # Séparation des données
    train = data.iloc[:train_end].copy()
    val = data.iloc[train_end:val_end].copy()
    test = data.iloc[val_end:].copy()

    return train, val, test