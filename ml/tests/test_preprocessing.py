import pandas as pd
import pytest

from ml.src.preprocessing import (
    filter_complete_windows,
    chronological_split
)


def test_filter_complete_windows():

    data = pd.DataFrame({
        "TOTAL_MEASUREMENTS": [10, 10, 6, 10],
        "VALID_ACTIVE_POWER_MEASUREMENTS": [10, 8, 6, 10]
    })

    result = filter_complete_windows(data)

    assert len(result) == 2
    assert (result["TOTAL_MEASUREMENTS"] == 10).all()
    assert (
        result["VALID_ACTIVE_POWER_MEASUREMENTS"] == 10
    ).all()

    assert list(result.index) == [0, 1]

    # Les données originales restent inchangées
    assert len(data) == 4


def test_chronological_split():

    data = pd.DataFrame({
        "WINDOW_START": pd.date_range(
            "2010-01-01",
            periods=100,
            freq="10min"
        )
    })

    data = data.sample(
        frac=1,
        random_state=42
    )

    train, val, test = chronological_split(data)

    assert len(train) == 70
    assert len(val) == 15
    assert len(test) == 15

    assert (
        train["WINDOW_START"].max()
        < val["WINDOW_START"].min()
    )

    assert (
        val["WINDOW_START"].max()
        < test["WINDOW_START"].min()
    )

    assert len(train) + len(val) + len(test) == len(data)


@pytest.mark.parametrize(
    "train_ratio, val_ratio",
    [
        (0, 0.15),
        (-0.1, 0.15),
        (0.7, 0),
        (0.8, 0.3),
        (0.7, 0.3)
    ]
)
def test_invalid_split_ratios(
    train_ratio,
    val_ratio
):

    with pytest.raises(ValueError):

        chronological_split(
            pd.DataFrame(),
            train_ratio=train_ratio,
            val_ratio=val_ratio
        )