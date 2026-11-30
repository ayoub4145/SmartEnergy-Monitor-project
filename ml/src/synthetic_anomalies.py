import numpy as np
import pandas as pd


ANOMALY_TYPES = [
    "power_spike",
    "power_drop",
    "voltage_shift",
    "power_instability",
    "multivariate"
]


POWER_FEATURES = [
    "AVG_ACTIVE_POWER",
    "MAX_ACTIVE_POWER",
    "MIN_ACTIVE_POWER",
    "STD_ACTIVE_POWER"
]


SUB_METERING_FEATURES = [
    "AVG_SUB_METERING_1",
    "AVG_SUB_METERING_2",
    "AVG_SUB_METERING_3"
]


def inject_synthetic_anomalies(
    data: pd.DataFrame,
    anomaly_ratio: float = 0.05,
    random_state: int = 42
) -> pd.DataFrame:
    """Injecte des anomalies synthétiques dans une copie des données."""

    if not 0 < anomaly_ratio < 1:
        raise ValueError("Proportion d'anomalies invalide.")

    rng = np.random.default_rng(random_state)

    result = data.copy().reset_index(drop=True)

    result["TRUE_LABEL"] = 0
    result["ANOMALY_TYPE"] = "original"

    n_anomalies = int(len(result) * anomaly_ratio)

    indices = rng.choice(
        len(result),
        size=n_anomalies,
        replace=False
    )

    groups = np.array_split(indices, len(ANOMALY_TYPES))

    for anomaly_type, group in zip(ANOMALY_TYPES, groups):

        for idx in group:

            if anomaly_type == "power_spike":

                factor = rng.uniform(2, 4)

                columns = (
                    POWER_FEATURES
                    + SUB_METERING_FEATURES
                    + ["AVG_INTENSITY", "AVG_REACTIVE_POWER"]
                )

                result.loc[idx, columns] *= factor

            elif anomaly_type == "power_drop":

                factor = rng.uniform(0.05, 0.25)

                columns = (
                    POWER_FEATURES
                    + SUB_METERING_FEATURES
                    + ["AVG_INTENSITY", "AVG_REACTIVE_POWER"]
                )

                result.loc[idx, columns] *= factor

            elif anomaly_type == "voltage_shift":

                old_voltage = result.loc[idx, "AVG_VOLTAGE"]

                factor = rng.uniform(0.85, 0.93)

                new_voltage = old_voltage * factor

                result.loc[idx, "AVG_VOLTAGE"] = new_voltage

                result.loc[idx, "AVG_INTENSITY"] *= (
                    old_voltage / new_voltage
                )

            elif anomaly_type == "power_instability":

                avg_power = result.loc[idx, "AVG_ACTIVE_POWER"]

                result.loc[idx, "MIN_ACTIVE_POWER"] = (
                    avg_power * 0.1
                )

                result.loc[idx, "MAX_ACTIVE_POWER"] = (
                    avg_power * rng.uniform(3, 5)
                )

                result.loc[idx, "STD_ACTIVE_POWER"] = (
                    avg_power * rng.uniform(0.8, 1.2)
                )

            elif anomaly_type == "multivariate":

                result.loc[idx, "AVG_REACTIVE_POWER"] += (
                    rng.uniform(0.4, 0.8)
                )

                result.loc[idx, "AVG_VOLTAGE"] += (
                    rng.uniform(5, 12)
                )

            result.loc[idx, "TRUE_LABEL"] = 1

            result.loc[idx, "ANOMALY_TYPE"] = anomaly_type

    return result

def generate_anomaly_scenario(
    data: pd.DataFrame,
    train_data: pd.DataFrame,
    scenario: str = "original",
    anomaly_ratio: float = 0.05,
    random_state: int = 42
) -> pd.DataFrame:
    """Génère différents scénarios d'anomalies synthétiques."""

    if scenario not in [
        "original",
        "subtle",
        "global_extreme"
    ]:
        raise ValueError(f"Scénario inconnu : {scenario}")

    result = inject_synthetic_anomalies(
        data=data,
        anomaly_ratio=anomaly_ratio,
        random_state=random_state
    )

    if scenario == "original":
        return result

    original = data.reset_index(drop=True)

    electrical_features = (
        POWER_FEATURES
        + SUB_METERING_FEATURES
        + [
            "AVG_INTENSITY",
            "AVG_REACTIVE_POWER",
            "AVG_VOLTAGE"
        ]
    )

    anomaly_mask = result["TRUE_LABEL"] == 1

    rng = np.random.default_rng(random_state)

    if scenario == "subtle":

        # Réduction de l'amplitude des modifications de 50 %
        result.loc[anomaly_mask, electrical_features] = (
            original.loc[anomaly_mask, electrical_features]
            + 0.5 * (
                result.loc[anomaly_mask, electrical_features]
                - original.loc[anomaly_mask, electrical_features]
            )
        )

    elif scenario == "global_extreme":

        # Restauration des valeurs avant modification
        result[electrical_features] = (
            original[electrical_features].copy()
        )

        power_reference = train_data[
            "AVG_ACTIVE_POWER"
        ].quantile(0.999)

        voltage_reference = train_data[
            "AVG_VOLTAGE"
        ].quantile(0.001)

        indices = np.flatnonzero(
            anomaly_mask.to_numpy()
        )

        rng.shuffle(indices)

        power_indices, voltage_indices = np.array_split(
            indices, 2
        )

        # Surconsommations extrêmes
        for idx in power_indices:

            current_power = result.loc[
                idx, "AVG_ACTIVE_POWER"
            ]

            target_power = max(
                power_reference * rng.uniform(1.2, 1.8),
                current_power * 1.1
            )

            factor = target_power / max(
                current_power, 1e-8
            )

            columns = (
                POWER_FEATURES
                + SUB_METERING_FEATURES
                + [
                    "AVG_INTENSITY",
                    "AVG_REACTIVE_POWER"
                ]
            )

            result.loc[idx, columns] *= factor

            result.loc[idx, "ANOMALY_TYPE"] = (
                "extreme_power"
            )

        # Sous-tensions extrêmes
        for idx in voltage_indices:

            old_voltage = result.loc[
                idx, "AVG_VOLTAGE"
            ]

            new_voltage = min(
                voltage_reference * rng.uniform(0.85, 0.95),
                old_voltage * 0.95
            )

            result.loc[idx, "AVG_VOLTAGE"] = new_voltage

            result.loc[idx, "AVG_INTENSITY"] *= (
                old_voltage / new_voltage
            )

            result.loc[idx, "ANOMALY_TYPE"] = (
                "extreme_voltage"
            )

    return result