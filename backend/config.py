"""Configuration de l'API, lue depuis les variables d'environnement (.env)."""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*(\.[A-Za-z_][A-Za-z0-9_$]*){0,2}$")


def _table_name(env_var: str, default: str) -> str:
    """Lit un nom de table et refuse tout ce qui n'est pas un identifiant SQL."""

    value = os.getenv(env_var, default).strip()

    if not _IDENTIFIER.match(value):
        raise ValueError(f"Nom de table invalide pour {env_var} : {value!r}")

    return value


def _path(env_var: str, default: Path) -> Path:
    value = os.getenv(env_var)
    if not value:
        return default
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    features_table: str = field(
        default_factory=lambda: _table_name(
            "GOLD_FEATURES_TABLE", "SMARTENERGY_DB.GOLD.ENERGY_FEATURES"
        )
    )
    anomalies_table: str = field(
        default_factory=lambda: _table_name(
            "ANOMALY_RESULTS_TABLE", "SMARTENERGY_DB.ML.ANOMALY_RESULTS"
        )
    )
    model_path: Path = field(
        default_factory=lambda: _path(
            "MODEL_PATH", PROJECT_ROOT / "ml" / "models" / "anomaly_pipeline.joblib"
        )
    )
    manifest_path: Path = field(
        default_factory=lambda: _path(
            "MODEL_MANIFEST_PATH", PROJECT_ROOT / "ml" / "models" / "model_manifest.json"
        )
    )
    experiments_path: Path = field(
        default_factory=lambda: _path(
            "MLFLOW_EXPERIMENTS_CSV", PROJECT_ROOT / "ml" / "reports" / "mlflow_experiments.csv"
        )
    )
    max_rows: int = field(default_factory=lambda: int(os.getenv("API_MAX_ROWS", "50000")))
    max_predict_rows: int = field(
        default_factory=lambda: int(os.getenv("API_MAX_PREDICT_ROWS", "5000"))
    )


def get_settings() -> Settings:
    return Settings()
