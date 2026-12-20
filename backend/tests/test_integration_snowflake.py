import os
import pytest
from dotenv import load_dotenv

load_dotenv()
pytestmark = pytest.mark.skipif(
    not os.getenv("SNOWFLAKE_PASSWORD"),
    reason="Pas d'identifiants Snowflake (.env)",
)
from fastapi.testclient import TestClient
from backend.main import create_app


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as c:
        yield c


def test_health_snowflake_et_modele(client):
    response = client.get("/health", params={"check_snowflake": True})
    assert response.status_code == 200
    body = response.json()
    assert body["model_loaded"] is True
    assert body["snowflake"] == "ok"

def test_resultats_anomalies(client):
    # 1. On appelle l'endpoint, comme dans le navigateur
    response = client.get("/anomalies/summary")
    assert response.status_code == 200          # 200 = succès

    # 2. La réponse est une liste de lignes (une par jeu de données)
    lignes = response.json()

    # 3. On garde la ligne du jeu "test"
    test = [l for l in lignes if l["DATA_SPLIT"] == "test"]
    assert len(test) == 1                        # elle doit exister

    # 4. Elle doit contenir des fenêtres et quelques anomalies
    assert test[0]["OBSERVATIONS"] > 0
    assert 0 < test[0]["ANOMALIES"] < test[0]["OBSERVATIONS"]

def test_consommation(client):
    response = client.get("/consumption", params={"granularity": "day", "limit": 10})
    assert response.status_code == 200
    lignes = response.json()
    assert len(lignes) == 10
    assert "AVG_ACTIVE_POWER" in lignes[0]

from backend.repository import FEATURE_COLUMNS


def test_predict_coherent_avec_snowflake(client):
    # 1. Quelques anomalies déjà calculées par le pipeline et stockées dans Snowflake
    stockees = client.get(
        "/anomalies",
        params={"data_split": "test", "only_anomalies": True, "limit": 5},
    ).json()
    assert len(stockees) == 5

    # 2. On garde seulement les colonnes acceptées par /predict
    observations = [
        {col: ligne[col] for col in ["WINDOW_START", *FEATURE_COLUMNS]}
        for ligne in stockees
    ]

    # 3. On les fait rescorer par l'API
    response = client.post("/predict", json={"observations": observations})
    assert response.status_code == 200
    predictions = response.json()["predictions"]

    # 4. Même score et même décision que dans Snowflake
    for stockee, predite in zip(stockees, predictions):
        assert predite["ANOMALY_SCORE"] == pytest.approx(stockee["ANOMALY_SCORE"], rel=1e-6)
        assert predite["IS_ANOMALY"] is True