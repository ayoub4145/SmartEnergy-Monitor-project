from datetime import datetime

import pytest

from backend.config import _table_name


def test_limit_is_capped(repository, connection):
    repository.get_anomalies(limit=10**9)
    _, params = connection.queries[-1]
    assert params["limit"] == repository.settings.max_rows


def test_time_filters_are_bound_parameters(repository, connection):
    start, end = datetime(2010, 1, 1), datetime(2010, 2, 1)
    repository.get_consumption(start=start, end=end, granularity="10min")
    sql, params = connection.queries[-1]
    assert "%(start)s" in sql and "%(end)s" in sql
    assert params["start"] == start and params["end"] == end
    assert "ENERGY_FEATURES" in sql


def test_connection_closed_after_query(repository, connection):
    repository.get_anomaly_summary()
    repository.get_daily_anomalies()
    assert connection.closed == 2


def test_invalid_split_and_granularity(repository):
    with pytest.raises(ValueError):
        repository.get_anomalies(data_split="train")
    with pytest.raises(ValueError):
        repository.get_consumption(granularity="week")


def test_table_name_rejects_injection(monkeypatch):
    monkeypatch.setenv("ANOMALY_RESULTS_TABLE", "ML.X; DROP TABLE Y")
    with pytest.raises(ValueError):
        _table_name("ANOMALY_RESULTS_TABLE", "ML.ANOMALY_RESULTS")
