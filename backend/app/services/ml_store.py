"""Cached loader for pre-trained model artifacts, customer insights, and experiment outputs."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from app.core.config import get_settings
from app.core.logging import get_logger
from app.ml.data_loader import get_active_feature_columns, load_and_prepare_dataset

logger = get_logger(__name__)


class ArtifactNotReadyError(RuntimeError):
    """Raised when trained model artifacts are not yet generated."""


class MLStore:
    """In-memory cache over persisted Parquet datasets, JSON summaries, and joblib pipelines."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.processed_dir = Path(self.settings.processed_dir)
        self.models_dir = Path(self.settings.models_dir)
        self._summary: dict[str, Any] | None = None
        self._insights: pd.DataFrame | None = None
        self._dataset: pd.DataFrame | None = None
        self._loaded_models: dict[str, Any] = {}

    def invalidate(self) -> None:
        self._summary = None
        self._insights = None
        self._dataset = None
        self._loaded_models.clear()

    def is_ready(self) -> bool:
        return (
            (self.processed_dir / "experiment_summary.json").exists()
            and (self.processed_dir / "customer_insights.parquet").exists()
            and (self.models_dir / "uplift_causal_forest_dml.joblib").exists()
        )

    def get_summary(self) -> dict[str, Any]:
        if self._summary is None:
            path = self.processed_dir / "experiment_summary.json"
            if not path.exists():
                raise ArtifactNotReadyError("Experiment summary not found. Run training pipeline first.")
            with open(path, "r", encoding="utf-8") as f:
                self._summary = json.load(f)
        return self._summary

    def get_insights(self) -> pd.DataFrame:
        if self._insights is None:
            path = self.processed_dir / "customer_insights.parquet"
            if not path.exists():
                raise ArtifactNotReadyError("Customer insights not found. Run training pipeline first.")
            self._insights = pd.read_parquet(path)
        return self._insights

    def get_dataset(self) -> pd.DataFrame:
        if self._dataset is None:
            df, _ = load_and_prepare_dataset()
            self._dataset = df
        return self._dataset

    def get_active_columns(self) -> tuple[list[str], list[str]]:
        summary = self.get_summary()
        const_cols = summary.get("validation_report", {}).get("constant_columns", ["PC160", "FACTOR3"])
        return get_active_feature_columns(const_cols)

    def load_artifact(self, filename: str) -> Any:
        if filename not in self._loaded_models:
            path = self.models_dir / filename
            if not path.exists():
                raise ArtifactNotReadyError(f"Model artifact not found: {filename}")
            self._loaded_models[filename] = joblib.load(path)
        return self._loaded_models[filename]


@lru_cache()
def get_ml_store() -> MLStore:
    return MLStore()
