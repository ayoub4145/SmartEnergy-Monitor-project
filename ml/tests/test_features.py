import numpy as np
import pandas as pd
import pytest

from ml.src.features import (
    add_temporal_features,
    get_feature_columns
)


@pytest.mark.parametrize(
    "config_name, expected_count",
    [
        ("full", 10),
        ("reduced", 7),
        ("full_temporal", 15),
        ("reduced_temporal", 12)
    ]
)
def test_feature_configurations(
    config_name,
    expected_count
):

    features = get_feature_columns(config_name)

    assert len(features) == expected_count
    assert len(features) == len(set(features))


def test_invalid_feature_configuration():

    with pytest.raises(ValueError):
        get_feature_columns("unknown")


def test_temporal_features():

    data = pd.DataFrame({
        "WINDOW_START": pd.to_datetime([
            "2010-01-01 00:00:00",
            "2010-01-02 06:00:00",
            "2010-01-03 12:00:00",
            "2010-01-04 18:00:00"
        ])
    })

    result = add_temporal_features(data)

    assert np.allclose(
        result["HOUR_SIN"],
        [0, 1, 0, -1]
    )

    assert np.allclose(
        result["HOUR_COS"],
        [1, 0, -1, 0]
    )

    assert np.allclose(result["MONTH_SIN"], 0)
    assert np.allclose(result["MONTH_COS"], 1)

    assert result["IS_WEEKEND"].tolist() == [
        0, 1, 1, 0
    ]

    assert len(result) == len(data)

    # Vérification de l'absence de modification en place
    assert list(data.columns) == ["WINDOW_START"]


def test_feature_configuration_independence():

    features = get_feature_columns("full")
    features.clear()

    assert len(get_feature_columns("full")) == 10