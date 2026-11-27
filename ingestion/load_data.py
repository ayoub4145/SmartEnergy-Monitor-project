from pathlib import Path
from ingestion.connection import get_connection

FILE_PATH = Path(
    "data/raw/household_power_consumption.txt"
).resolve()

STAGE = "SMARTENERGY_DB.BRONZE.ENERGY_STAGE"

TABLE = "SMARTENERGY_DB.BRONZE.RAW_ENERGY_CONSUMPTION_RAW"

FORMAT = "SMARTENERGY_DB.BRONZE.ENERGY_CSV_FORMAT"


def load_data():
    if not FILE_PATH.exists():
        raise FileNotFoundError(f"Dataset introuvable : {FILE_PATH}")

    conn = get_connection()

    try:
        cursor = conn.cursor()

        # 1. Transférer le fichier vers le stage Snowflake
        file_path = str(FILE_PATH)

        cursor.execute(
            f"PUT 'file://{file_path}' @{STAGE} "
            "AUTO_COMPRESS=TRUE OVERWRITE=TRUE"
        )

        print("Fichier transféré vers Snowflake.")

        # 2. Charger les données dans Bronze
        cursor.execute(f"""
            COPY INTO {TABLE}
            FROM @{STAGE}
            FILE_FORMAT = (FORMAT_NAME = '{FORMAT}')
            ON_ERROR = 'ABORT_STATEMENT'
        """)

        print("Résultat du chargement :")
        for row in cursor.fetchall():
            print(row)

        cursor.close()

    finally:
        conn.close()


if __name__ == "__main__":
    load_data()