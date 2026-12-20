"""Accès en lecture aux tables Snowflake (Gold et résultats d'anomalies)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

import pandas as pd

from backend.config import Settings

GRANULARITIES = {"10min", "hour", "day"}
DATA_SPLITS = {"validation", "test", "production"}

FEATURE_COLUMNS = [
    "AVG_ACTIVE_POWER",
    "MAX_ACTIVE_POWER",
    "MIN_ACTIVE_POWER",
    "STD_ACTIVE_POWER",
    "AVG_REACTIVE_POWER",
    "AVG_VOLTAGE",
    "AVG_INTENSITY",
    "AVG_SUB_METERING_1",
    "AVG_SUB_METERING_2",
    "AVG_SUB_METERING_3",
]


def _default_connection_factory():
    # Import tardif : l'API démarre même sans connecteur configuré (tests, mode modèle seul).
    from ingestion.connection import get_connection

    return get_connection()


class SnowflakeRepository:
    def __init__(
        self,
        settings: Settings,
        connection_factory: Callable[[], Any] | None = None,
    ):
        self.settings = settings
        self._connect = connection_factory or _default_connection_factory

    # --- utilitaire -------------------------------------------------------

    def _query(self, sql: str, params: dict | None = None) -> pd.DataFrame:
        conn = self._connect()
        try:
            with conn.cursor() as cursor:
                cursor.execute(sql, params or {})
                rows = cursor.fetchall()
                columns = [col[0] for col in cursor.description]
            return pd.DataFrame(rows, columns=columns)
        finally:
            conn.close()

    @staticmethod
    def _time_filters(
        start: datetime | None, end: datetime | None, params: dict
    ) -> list[str]:
        clauses = []
        if start is not None:
            clauses.append("WINDOW_START >= %(start)s")
            params["start"] = start
        if end is not None:
            clauses.append("WINDOW_START <= %(end)s")
            params["end"] = end
        return clauses

    def _limit(self, limit: int) -> int:
        return max(1, min(int(limit), self.settings.max_rows))

    # --- requêtes ---------------------------------------------------------

    def ping(self) -> bool:
        self._query("SELECT 1 AS OK")
        return True

    def get_consumption(
        self,
        start: datetime | None = None,
        end: datetime | None = None,
        granularity: str = "hour",
        limit: int = 10000,
    ) -> pd.DataFrame:
        """Consommation issue de la couche Gold, agrégée à la granularité demandée."""

        if granularity not in GRANULARITIES:
            raise ValueError(f"Granularité invalide : {granularity}")

        params: dict = {"limit": self._limit(limit)}
        clauses = self._time_filters(start, end, params)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        if granularity == "10min":
            sql = f"""
                SELECT WINDOW_START, {', '.join(FEATURE_COLUMNS)},
                       ACTIVE_POWER_COMPLETENESS
                FROM {self.settings.features_table}
                {where}
                ORDER BY WINDOW_START
                LIMIT %(limit)s
            """
        else:
            sql = f"""
                SELECT DATE_TRUNC('{granularity}', WINDOW_START) AS WINDOW_START,
                       AVG(AVG_ACTIVE_POWER)   AS AVG_ACTIVE_POWER,
                       MAX(MAX_ACTIVE_POWER)   AS MAX_ACTIVE_POWER,
                       MIN(MIN_ACTIVE_POWER)   AS MIN_ACTIVE_POWER,
                       STDDEV(AVG_ACTIVE_POWER) AS STD_ACTIVE_POWER,
                       AVG(AVG_REACTIVE_POWER) AS AVG_REACTIVE_POWER,
                       AVG(AVG_VOLTAGE)        AS AVG_VOLTAGE,
                       AVG(AVG_INTENSITY)      AS AVG_INTENSITY,
                       AVG(AVG_SUB_METERING_1) AS AVG_SUB_METERING_1,
                       AVG(AVG_SUB_METERING_2) AS AVG_SUB_METERING_2,
                       AVG(AVG_SUB_METERING_3) AS AVG_SUB_METERING_3,
                       AVG(ACTIVE_POWER_COMPLETENESS) AS ACTIVE_POWER_COMPLETENESS
                FROM {self.settings.features_table}
                {where}
                GROUP BY 1
                ORDER BY 1
                LIMIT %(limit)s
            """

        return self._query(sql, params)

    def get_anomalies(
        self,
        start: datetime | None = None,
        end: datetime | None = None,
        data_split: str | None = None,
        model_version: str | None = None,
        only_anomalies: bool = False,
        limit: int = 10000,
    ) -> pd.DataFrame:
        """Historique des détections enregistré par le pipeline ML."""

        params: dict = {"limit": self._limit(limit)}
        clauses = self._time_filters(start, end, params)

        if data_split is not None:
            if data_split not in DATA_SPLITS:
                raise ValueError(f"DATA_SPLIT invalide : {data_split}")
            clauses.append("DATA_SPLIT = %(split)s")
            params["split"] = data_split
        if model_version is not None:
            clauses.append("MODEL_VERSION = %(model_version)s")
            params["model_version"] = model_version
        if only_anomalies:
            clauses.append("IS_ANOMALY")

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        sql = f"""
            SELECT WINDOW_START, {', '.join(FEATURE_COLUMNS)},
                   ANOMALY_SCORE, IS_ANOMALY, ANOMALY_THRESHOLD,
                   MODEL_NAME, MODEL_VERSION, DATA_SPLIT, PREDICTED_AT
            FROM {self.settings.anomalies_table}
            {where}
            ORDER BY WINDOW_START
            LIMIT %(limit)s
        """
        return self._query(sql, params)

    def get_anomaly_summary(self) -> pd.DataFrame:
        """Volume, taux d'alerte et période couverte par split et par version."""

        sql = f"""
            SELECT DATA_SPLIT, MODEL_NAME, MODEL_VERSION,
                   COUNT(*)                     AS OBSERVATIONS,
                   COUNT_IF(IS_ANOMALY)         AS ANOMALIES,
                   COUNT_IF(IS_ANOMALY) / COUNT(*)::FLOAT AS ALERT_RATE,
                   AVG(ANOMALY_SCORE)           AS AVG_SCORE,
                   MAX(ANOMALY_SCORE)           AS MAX_SCORE,
                   MIN(WINDOW_START)            AS PERIOD_START,
                   MAX(WINDOW_START)            AS PERIOD_END,
                   MAX(PREDICTED_AT)            AS LAST_PREDICTED_AT
            FROM {self.settings.anomalies_table}
            GROUP BY DATA_SPLIT, MODEL_NAME, MODEL_VERSION
            ORDER BY PERIOD_START
        """
        return self._query(sql)

    def get_daily_anomalies(
        self,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> pd.DataFrame:
        """Nombre d'anomalies par jour, pour les graphiques de tendance."""

        params: dict = {}
        clauses = self._time_filters(start, end, params)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        sql = f"""
            SELECT DATE_TRUNC('day', WINDOW_START) AS DAY,
                   COUNT(*)                AS OBSERVATIONS,
                   COUNT_IF(IS_ANOMALY)    AS ANOMALIES,
                   MAX(ANOMALY_SCORE)      AS MAX_SCORE
            FROM {self.settings.anomalies_table}
            {where}
            GROUP BY 1
            ORDER BY 1
        """
        return self._query(sql, params)
