import argparse
from time import perf_counter

import pandas as pd

from ml.src.data_loader import load_training_data
from ml.src.preprocessing import filter_complete_windows
from ml.src.predict import load_model, predict_anomalies
from ml.src.snowflake_writer import (
    validate_results,
    write_anomaly_results
)


def run_pipeline(
    write_to_snowflake: bool = False
) -> pd.DataFrame:
    """Exécute le pipeline de détection avec le modèle sauvegardé."""

    start_time = perf_counter()

    # 1. Chargement du modèle
    artifact = load_model()

    print("Modèle :", artifact["model_name"])
    print("Version :", artifact["model_version"])
    print("Seuil :", artifact["threshold"])

    # 2. Chargement des données
    data = load_training_data()

    print("Observations chargées :", len(data))

    # 3. Filtrage des fenêtres incomplètes
    clean_data = filter_complete_windows(data)

    print("Observations valides :", len(clean_data))

    # 4. Sélection des périodes historiques
    timestamps = pd.to_datetime(clean_data["WINDOW_START"])

    validation_data = clean_data.loc[
        (timestamps >= "2009-09-13 17:00:00")
        & (timestamps <= "2010-04-18 18:20:00")
    ].copy()

    test_data = clean_data.loc[
        (timestamps >= "2010-04-18 18:30:00")
        & (timestamps <= "2010-11-26 20:50:00")
    ].copy()

    # 5. Prédiction sur les observations non utilisées
    # pendant l'entraînement
    validation_results = predict_anomalies(
        validation_data,
        artifact
    )

    validation_results["DATA_SPLIT"] = "validation"

    test_results = predict_anomalies(
        test_data,
        artifact
    )

    test_results["DATA_SPLIT"] = "test"

    # 6. Regroupement et validation des résultats
    results = pd.concat(
        [validation_results, test_results],
        ignore_index=True
    )

    results = validate_results(results)

    # 7. Résumé des prédictions
    summary = results.groupby("DATA_SPLIT").agg(
        observations=("IS_ANOMALY", "size"),
        anomalies=("IS_ANOMALY", "sum"),
        alert_rate=("IS_ANOMALY", "mean")
    )

    summary["alert_rate"] *= 100

    print("\nRésumé des prédictions :")
    print(summary.round(4))

    # 8. Export optionnel
    if write_to_snowflake:
        written_rows = write_anomaly_results(results)

        print(
            "\nObservations traitées pour l'export :",
            written_rows
        )
    else:
        print("\nMode simulation : aucune écriture Snowflake.")

    elapsed_time = perf_counter() - start_time

    print(f"Temps total : {elapsed_time:.2f} secondes")

    return results


def main():
    """Point d'entrée du pipeline ML."""

    parser = argparse.ArgumentParser(
        description="Pipeline SmartEnergy Monitor"
    )

    parser.add_argument(
        "--write",
        action="store_true",
        help="Enregistre les prédictions dans Snowflake."
    )

    args = parser.parse_args()

    run_pipeline(
        write_to_snowflake=args.write
    )


if __name__ == "__main__":
    main()