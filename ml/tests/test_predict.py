from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import sklearn

from ml.src.predict import (
    load_model,
    predict_anomalies,
    validate_artifact
)


@pytest.fixture
def artifact():

    model = Mock()

    model.score_samples.return_value = np.array([
        -1.0, -1.5, -2.0
    ])

    return {
        "model": model,
        "model_name": "lof",
        "model_version": "1.0.0",
        "features": ["FEATURE_A", "FEATURE_B"],
        "threshold": 1.5,
        "sklearn_version": sklearn.__version__
    }


@pytest.fixture
def input_data():

    return pd.DataFrame({
        "FEATURE_A": [1.0, 2.0, 3.0],
        "FEATURE_B": [4.0, 5.0, 6.0]
    })


def test_calibrated_threshold(
    artifact,
    input_data
):

    result = predict_anomalies(
        input_data,
        artifact
    )

    assert np.allclose(
        result["ANOMALY_SCORE"],
        [1.0, 1.5, 2.0]
    )

    # Un score égal au seuil ne déclenche pas d'alerte
    assert result["IS_ANOMALY"].tolist() == [0, 0, 1]

    assert (result["ANOMALY_THRESHOLD"] == 1.5).all()
    assert (result["MODEL_NAME"] == "lof").all()
    assert (result["MODEL_VERSION"] == "1.0.0").all()

    assert "IS_ANOMALY" not in input_data.columns


def test_feature_order(artifact, input_data):

    reversed_data = input_data[
        ["FEATURE_B", "FEATURE_A"]
    ]

    predict_anomalies(reversed_data, artifact)

    model_input = (
        artifact["model"]
        .score_samples.call_args.args[0]
    )

    assert list(model_input.columns) == [
        "FEATURE_A", "FEATURE_B"
    ]


def test_missing_features(artifact, input_data):

    with pytest.raises(ValueError):
        predict_anomalies(
            input_data.drop(columns="FEATURE_A"),
            artifact
        )


def test_empty_input(artifact, input_data):

    with pytest.raises(ValueError):
        predict_anomalies(
            input_data.iloc[:0],
            artifact
        )


def test_duplicate_columns(artifact, input_data):

    duplicated_data = pd.concat(
        [input_data, input_data],
        axis=1
    )

    with pytest.raises(ValueError):
        predict_anomalies(
            duplicated_data,
            artifact
        )


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf]
)
def test_non_finite_input(
    artifact,
    input_data,
    invalid_value
):

    input_data.loc[0, "FEATURE_A"] = invalid_value

    with pytest.raises(ValueError):
        predict_anomalies(input_data, artifact)


def test_non_finite_scores(artifact, input_data):

    artifact["model"].score_samples.return_value = (
        np.array([-1.0, np.nan, -2.0])
    )

    with pytest.raises(ValueError):
        predict_anomalies(input_data, artifact)


def test_invalid_score_shape(artifact, input_data):

    artifact["model"].score_samples.return_value = (
        np.array([-1.0])
    )

    with pytest.raises(ValueError):
        predict_anomalies(input_data, artifact)


@pytest.mark.parametrize(
    "threshold",
    [np.nan, np.inf, "invalid", True, None]
)
def test_invalid_threshold(artifact, threshold):

    artifact["threshold"] = threshold

    with pytest.raises(ValueError):
        validate_artifact(artifact)


def test_missing_artifact_metadata(artifact):

    del artifact["threshold"]

    with pytest.raises(ValueError):
        validate_artifact(artifact)


def test_incompatible_sklearn_version(artifact):

    artifact["sklearn_version"] = "0.0.0"

    with pytest.raises(ValueError):
        validate_artifact(artifact)


def test_missing_model_file(tmp_path):

    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.joblib")


def test_real_model_loading():

    artifact = load_model()

    assert artifact["model_name"] == "lof"
    assert artifact["model_version"] == "1.0.0"

    assert len(artifact["features"]) == 10

    assert artifact["threshold"] == pytest.approx(
        1.7285070033530274,
        rel=0,
        abs=1e-12
    )