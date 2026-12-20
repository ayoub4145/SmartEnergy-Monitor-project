import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sklearn
from fastapi.testclient import TestClient

from backend.config import get_settings
from backend.main import create_app
from backend.model_service import ModelService
from backend.repository import FEATURE_COLUMNS, SnowflakeRepository


class FakeModel:
    """Score = puissance active moyenne (négative, comme score_samples de sklearn)."""

    def score_samples(self, X):
        return -np.asarray(X["AVG_ACTIVE_POWER"], dtype=float)


def fake_artifact() -> dict:
    return {
        "model": FakeModel(),
        "model_name": "lof",
        "model_version": "1.0.0",
        "features": list(FEATURE_COLUMNS),
        "threshold": 3.0,
        "sklearn_version": sklearn.__version__,
    }


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn
        self.description = []

    def execute(self, sql, params=None):
        self.conn.queries.append((sql, params))
        df = self.conn.result
        self.description = [(c,) for c in df.columns]
        self._rows = [tuple(r) for r in df.itertuples(index=False)]

    def fetchall(self):
        return self._rows

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeConnection:
    def __init__(self, result: pd.DataFrame | None = None, fail: bool = False):
        self.result = result if result is not None else pd.DataFrame({"OK": [1]})
        self.fail = fail
        self.queries: list = []
        self.closed = 0

    def cursor(self):
        if self.fail:
            raise RuntimeError("connexion refusée")
        return FakeCursor(self)

    def close(self):
        self.closed += 1


@pytest.fixture
def settings(tmp_path: Path):
    manifest = tmp_path / "model_manifest.json"
    manifest.write_text(
        json.dumps({"model_name": "lof", "model_version": "1.0.0", "features": FEATURE_COLUMNS})
    )
    experiments = tmp_path / "mlflow_experiments.csv"
    pd.DataFrame(
        {
            "run_id": ["a", "b"],
            "tags.mlflow.runName": ["lof_full", "zscore_full"],
            "tags.stage": ["baseline_comparison", "baseline_comparison"],
            "metrics.f1_score": [0.7, 0.4],
            "metrics.roc_auc": [0.95, 0.77],
        }
    ).to_csv(experiments, index=False)
    return replace(
        get_settings(),
        model_path=tmp_path / "model.joblib",
        manifest_path=manifest,
        experiments_path=experiments,
    )


@pytest.fixture
def connection():
    return FakeConnection()


@pytest.fixture
def repository(settings, connection):
    return SnowflakeRepository(settings, connection_factory=lambda: connection)


@pytest.fixture
def model_service(settings):
    return ModelService(settings, loader=lambda _path: fake_artifact())


@pytest.fixture
def client(repository, model_service):
    app = create_app(repository=repository, model_service=model_service, preload_model=True)
    with TestClient(app) as test_client:
        yield test_client


def observation(power: float, **overrides) -> dict:
    row = {name: 1.0 for name in FEATURE_COLUMNS}
    row["AVG_ACTIVE_POWER"] = power
    row.update(overrides)
    return row
