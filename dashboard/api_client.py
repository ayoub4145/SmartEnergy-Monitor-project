"""Client HTTP minimal vers l'API FastAPI."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import requests

DEFAULT_API_URL = os.getenv("API_URL", "http://localhost:8000")


class ApiError(RuntimeError):
    pass


class ApiClient:
    def __init__(self, base_url: str = DEFAULT_API_URL, timeout: float = 60):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs) -> Any:
        try:
            response = requests.request(
                method, f"{self.base_url}{path}", timeout=self.timeout, **kwargs
            )
        except requests.RequestException as exc:
            raise ApiError(f"API injoignable ({self.base_url}) : {exc}") from exc
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise ApiError(f"{response.status_code} : {detail}")
        return response.json()

    def get(self, path: str, **params) -> Any:
        params = {k: v for k, v in params.items() if v is not None}
        return self._request("GET", path, params=params)

    def get_frame(self, path: str, date_columns: tuple[str, ...] = (), **params) -> pd.DataFrame:
        df = pd.DataFrame(self.get(path, **params))
        for column in date_columns:
            if column in df.columns:
                df[column] = pd.to_datetime(df[column])
        return df

    def predict(self, observations: list[dict]) -> dict:
        return self._request("POST", "/predict", json={"observations": observations})
