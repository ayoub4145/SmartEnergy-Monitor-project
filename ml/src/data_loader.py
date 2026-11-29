import pandas as pd

from ingestion.connection import get_connection


def load_training_data() -> pd.DataFrame:
    """
    Charge les données d'entraînement depuis Snowflake
    dans l'ordre chronologique.

    Returns:
        pd.DataFrame: Jeu de données électrique.
    """

    query = """
    SELECT *
    FROM SMARTENERGY_DB.ML.ENERGY_TRAINING_DATASET
    ORDER BY WINDOW_START
    """

    conn = get_connection()

    try:
        with conn.cursor() as cursor:
            cursor.execute(query)

            rows = cursor.fetchall()
            columns = [col[0] for col in cursor.description]

        return pd.DataFrame(rows, columns=columns)

    finally:
        conn.close()