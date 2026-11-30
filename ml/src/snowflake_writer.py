from uuid import uuid4

import pandas as pd

from snowflake.connector.pandas_tools import write_pandas

from ingestion.connection import get_connection
from ml.src.features import FULL_FEATURES


DATABASE = "SMARTENERGY_DB"
SCHEMA = "ML"
TABLE_NAME = "ANOMALY_RESULTS"

TARGET_TABLE = f"{DATABASE}.{SCHEMA}.{TABLE_NAME}"

RESULT_COLUMNS = [
    "WINDOW_START",
    *FULL_FEATURES,
    "ANOMALY_SCORE",
    "IS_ANOMALY",
    "ANOMALY_THRESHOLD",
    "MODEL_NAME",
    "MODEL_VERSION",
    "DATA_SPLIT"
]


def create_results_table(conn) -> None:
    """Crée la table des résultats si elle n'existe pas."""

    query = f"""
    CREATE TABLE IF NOT EXISTS {TARGET_TABLE} (
        WINDOW_START TIMESTAMP_NTZ NOT NULL,

        AVG_ACTIVE_POWER FLOAT,
        MAX_ACTIVE_POWER FLOAT,
        MIN_ACTIVE_POWER FLOAT,
        STD_ACTIVE_POWER FLOAT,
        AVG_REACTIVE_POWER FLOAT,
        AVG_VOLTAGE FLOAT,
        AVG_INTENSITY FLOAT,
        AVG_SUB_METERING_1 FLOAT,
        AVG_SUB_METERING_2 FLOAT,
        AVG_SUB_METERING_3 FLOAT,

        ANOMALY_SCORE FLOAT NOT NULL,
        IS_ANOMALY BOOLEAN NOT NULL,
        ANOMALY_THRESHOLD FLOAT NOT NULL,

        MODEL_NAME VARCHAR NOT NULL,
        MODEL_VERSION VARCHAR NOT NULL,
        DATA_SPLIT VARCHAR NOT NULL,

        PREDICTED_AT TIMESTAMP_NTZ
            DEFAULT CURRENT_TIMESTAMP(),

        PRIMARY KEY (WINDOW_START, MODEL_VERSION)
    )
    """

    with conn.cursor() as cursor:
        cursor.execute(query)


def write_anomaly_results(
    results: pd.DataFrame
) -> int:
    """Insère ou actualise les prédictions dans Snowflake."""

    if results.empty:
        raise ValueError("Aucun résultat à enregistrer.")

    data = results[RESULT_COLUMNS].copy()

    data["WINDOW_START"] = pd.to_datetime(
        data["WINDOW_START"]
    )

    data["IS_ANOMALY"] = data["IS_ANOMALY"].astype(bool)

    if data.duplicated(
        subset=["WINDOW_START", "MODEL_VERSION"]
    ).any():
        raise ValueError("Clés de prédiction dupliquées.")

    staging_table = f"TMP_ANOMALIES_{uuid4().hex.upper()}"

    staging_full_name = (
        f"{DATABASE}.{SCHEMA}.{staging_table}"
    )

    conn = get_connection()

    try:
        create_results_table(conn)

        with conn.cursor() as cursor:

            cursor.execute(f"""
                CREATE TEMPORARY TABLE {staging_full_name}
                LIKE {TARGET_TABLE}
            """)

        success, _, nrows, _ = write_pandas(
            conn=conn,
            df=data,
            table_name=staging_table,
            database=DATABASE,
            schema=SCHEMA,
            use_logical_type=True
        )

        if not success or nrows != len(data):
            raise RuntimeError(
                "Échec du chargement des prédictions."
            )

        update_columns = [
            column for column in RESULT_COLUMNS
            if column not in [
                "WINDOW_START",
                "MODEL_VERSION"
            ]
        ]

        update_clause = ", ".join(
            f"target.{column} = source.{column}"
            for column in update_columns
        )

        insert_columns = ", ".join(RESULT_COLUMNS)

        insert_values = ", ".join(
            f"source.{column}"
            for column in RESULT_COLUMNS
        )

        merge_query = f"""
        MERGE INTO {TARGET_TABLE} AS target
        USING {staging_full_name} AS source

        ON target.WINDOW_START = source.WINDOW_START
        AND target.MODEL_VERSION = source.MODEL_VERSION

        WHEN MATCHED THEN UPDATE SET
            {update_clause},
            target.PREDICTED_AT = CURRENT_TIMESTAMP()

        WHEN NOT MATCHED THEN INSERT (
            {insert_columns}
        )
        VALUES (
            {insert_values}
        )
        """

        with conn.cursor() as cursor:
            cursor.execute(merge_query)

        conn.commit()

        return nrows

    finally:
        conn.close()