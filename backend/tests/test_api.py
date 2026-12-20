from datetime import datetime
from decimal import Decimal

import pandas as pd
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.model_service import ModelService
from backend.tests.conftest import observation


def test_health_reports_loaded_model(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["snowflake"] == "not_checked"


def test_health_checks_snowflake(client):
    assert client.get("/health", params={"check_snowflake": True}).json()["snowflake"] == "ok"


def test_health_degraded_when_model_missing(settings, repository):
    def broken_loader(_path):
        raise FileNotFoundError("Modèle introuvable")

    service = ModelService(settings, loader=broken_loader)
    app = create_app(repository=repository, model_service=service, preload_model=True)
    with TestClient(app) as client:
        body = client.get("/health").json()
        assert body["status"] == "degraded"
        assert "introuvable" in body["model_error"]
        # La consultation des résultats reste possible sans modèle.
        assert client.get("/anomalies/summary").status_code == 200
        assert client.post(
            "/predict", json={"observations": [observation(1.0)]}
        ).status_code == 503


def test_predict_uses_calibrated_threshold(client):
    response = client.post(
        "/predict",
        json={
            "observations": [
                observation(1.0, WINDOW_START="2010-01-01T10:00:00"),
                observation(5.0, WINDOW_START="2010-01-01T10:10:00"),
            ]
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["model_name"] == "lof"
    assert body["threshold"] == 3.0
    assert body["n_anomalies"] == 1
    flags = [p["IS_ANOMALY"] for p in body["predictions"]]
    assert flags == [False, True]
    assert body["predictions"][1]["ANOMALY_SCORE"] == 5.0


def test_predict_rejects_missing_feature(client):
    row = observation(1.0)
    del row["AVG_VOLTAGE"]
    assert client.post("/predict", json={"observations": [row]}).status_code == 422


def test_predict_rejects_unknown_field_and_empty_list(client):
    assert client.post(
        "/predict", json={"observations": [observation(1.0, FOO=1)]}
    ).status_code == 422
    assert client.post("/predict", json={"observations": []}).status_code == 422


def test_predict_rejects_too_many_rows(client, model_service):
    limit = model_service.settings.max_predict_rows
    rows = [observation(1.0)] * (limit + 1)
    assert client.post("/predict", json={"observations": rows}).status_code == 422


def test_model_info_and_experiments(client):
    info = client.get("/model/info").json()
    assert info["model_name"] == "lof"
    assert info["loaded"] is True

    runs = client.get("/model/experiments").json()
    assert {r["run_name"] for r in runs} == {"lof_full", "zscore_full"}
    assert runs[0]["f1_score"] == 0.7


def test_anomalies_converts_snowflake_types(client, connection):
    connection.result = pd.DataFrame(
        {
            "WINDOW_START": [datetime(2010, 5, 1, 12, 0)],
            "ANOMALY_SCORE": [2.5],
            "IS_ANOMALY": [True],
            "ANOMALIES": [Decimal("3")],
        }
    )
    response = client.get(
        "/anomalies",
        params={"data_split": "test", "only_anomalies": True, "start": "2010-05-01"},
    )
    assert response.status_code == 200
    row = response.json()[0]
    assert row["ANOMALIES"] == 3.0
    assert row["WINDOW_START"].startswith("2010-05-01T12:00:00")

    sql, params = connection.queries[-1]
    assert "DATA_SPLIT = %(split)s" in sql and "IS_ANOMALY" in sql
    assert params["split"] == "test"


def test_anomalies_rejects_bad_split(client):
    assert client.get("/anomalies", params={"data_split": "train"}).status_code == 422


def test_consumption_granularity(client, connection):
    assert client.get("/consumption", params={"granularity": "day"}).status_code == 200
    assert "DATE_TRUNC('day'" in connection.queries[-1][0]
    assert client.get("/consumption", params={"granularity": "week"}).status_code == 422


def test_snowflake_failure_returns_503(client, connection):
    connection.fail = True
    response = client.get("/anomalies/daily")
    assert response.status_code == 503
    assert "Snowflake indisponible" in response.json()["detail"]
