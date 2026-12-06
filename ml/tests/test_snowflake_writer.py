from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from ml.src.features import FULL_FEATURES

from ml.src import snowflake_writer

from ml.src.snowflake_writer import (
    RESULT_COLUMNS,
    validate_results,
    write_anomaly_results
)


@pytest.fixture
def valid_results():

    data = pd.DataFrame({
        feature: [1.0, 2.0]
        for feature in FULL_FEATURES
    })

    data["WINDOW_START"] = pd.date_range(
        "2010-01-01",
        periods=2,
        freq="10min"
    )

    data["ANOMALY_SCORE"] = [1.0, 2.0]
    data["ANOMALY_THRESHOLD"] = 1.5
    data["IS_ANOMALY"] = [0, 1]

    data["MODEL_NAME"] = "lof"
    data["MODEL_VERSION"] = "1.0.0"
    data["DATA_SPLIT"] = "test"

    return data


def test_valid_results(valid_results):

    result = validate_results(valid_results)

    assert len(result) == 2
    assert list(result.columns) == RESULT_COLUMNS
    assert result["IS_ANOMALY"].dtype == bool
    assert result["IS_ANOMALY"].tolist() == [False, True]


def test_empty_results(valid_results):

    with pytest.raises(ValueError):
        validate_results(valid_results.iloc[:0])


def test_missing_columns(valid_results):

    with pytest.raises(ValueError):
        validate_results(
            valid_results.drop(columns="MODEL_VERSION")
        )


def test_duplicate_keys(valid_results):

    duplicated = pd.concat(
        [valid_results, valid_results],
        ignore_index=True
    )

    with pytest.raises(ValueError):
        validate_results(duplicated)


@pytest.mark.parametrize(
    "invalid_flag",
    ["False", "True", 2, -1, None]
)
def test_invalid_anomaly_flags(
    valid_results,
    invalid_flag
):

    valid_results["IS_ANOMALY"] = (
        valid_results["IS_ANOMALY"].astype(object)
    )

    valid_results.loc[0, "IS_ANOMALY"] = invalid_flag

    with pytest.raises(ValueError):
        validate_results(valid_results)


@pytest.mark.parametrize(
    "column",
    ["TRUE_LABEL", "ANOMALY_TYPE"]
)
def test_synthetic_results_rejected(
    valid_results,
    column
):

    valid_results[column] = 0

    with pytest.raises(ValueError):
        validate_results(valid_results)


def test_invalid_data_split(valid_results):

    valid_results["DATA_SPLIT"] = "synthetic"

    with pytest.raises(ValueError):
        validate_results(valid_results)


def test_inconsistent_prediction(valid_results):

    valid_results.loc[0, "IS_ANOMALY"] = 1

    with pytest.raises(ValueError):
        validate_results(valid_results)


def test_non_finite_results(valid_results):

    valid_results.loc[0, "ANOMALY_SCORE"] = np.inf

    with pytest.raises(ValueError):
        validate_results(valid_results)


def test_invalid_timestamp_alignment(valid_results):

    valid_results.loc[0, "WINDOW_START"] = pd.Timestamp(
        "2010-01-01 00:03:00"
    )

    with pytest.raises(ValueError):
        validate_results(valid_results)


def test_timezone_rejected(valid_results):

    valid_results["WINDOW_START"] = (
        valid_results["WINDOW_START"]
        .dt.tz_localize("UTC")
    )

    with pytest.raises(ValueError):
        validate_results(valid_results)


def test_writer_merge(valid_results, monkeypatch):

    connection = MagicMock()

    cursor = (
        connection.cursor.return_value
        .__enter__.return_value
    )

    monkeypatch.setattr(
        snowflake_writer,
        "get_connection",
        lambda: connection
    )

    monkeypatch.setattr(
        snowflake_writer,
        "write_pandas",
        lambda **kwargs: (True, 1, 2, None)
    )

    written_rows = write_anomaly_results(valid_results)

    assert written_rows == 2

    executed_queries = [
        call.args[0]
        for call in cursor.execute.call_args_list
    ]

    merge_query = next(
        query for query in executed_queries
        if "MERGE INTO" in query
    )

    assert "WHEN MATCHED THEN UPDATE" in merge_query
    assert "WHEN NOT MATCHED THEN INSERT" in merge_query

    assert (
        "target.WINDOW_START = source.WINDOW_START"
        in merge_query
    )

    assert (
        "target.MODEL_VERSION = source.MODEL_VERSION"
        in merge_query
    )

    connection.commit.assert_called_once()
    connection.close.assert_called_once()


def test_writer_loading_failure(
    valid_results,
    monkeypatch
):

    connection = MagicMock()

    monkeypatch.setattr(
        snowflake_writer,
        "get_connection",
        lambda: connection
    )

    monkeypatch.setattr(
        snowflake_writer,
        "write_pandas",
        lambda **kwargs: (False, 1, 0, None)
    )

    with pytest.raises(RuntimeError):
        write_anomaly_results(valid_results)

    connection.commit.assert_not_called()
    connection.close.assert_called_once()