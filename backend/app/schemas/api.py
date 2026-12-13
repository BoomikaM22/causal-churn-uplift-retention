"""Pydantic v2 request and response contracts for the FastAPI endpoints."""

from typing import Any
from pydantic import BaseModel, Field


class PredictCustomerRequest(BaseModel):
    customer_index: int | None = Field(default=None, description="Optional existing customer index (1..11896).")
    features: dict[str, Any] = Field(default_factory=dict, description="Optional raw feature overrides (PC1..PC160, FACTOR1..FACTOR18).")
    budget: float = Field(default=15000.0, gt=0)
    intervention_cost: float = Field(default=15.0, gt=0)
    customer_ltv: float = Field(default=350.0, gt=0)


class BatchPredictRequest(BaseModel):
    records: list[dict[str, Any]] = Field(..., min_length=1, max_length=500)


class TrainModelsRequest(BaseModel):
    models: list[str] | None = Field(default=None, description="Optional subset of model keys; omit to train full pipeline.")
    cv_folds: int = Field(default=5, ge=2, le=10)
    random_state: int = Field(default=42)


class RetentionOptimizeRequest(BaseModel):
    budget: float = Field(default=15000.0, ge=0)
    intervention_cost: float = Field(default=15.0, gt=0)
    customer_ltv: float = Field(default=350.0, gt=0)
    min_net_value: float = Field(default=0.0)
    max_customers: int | None = Field(default=None, ge=1)
    split_filter: str = Field(default="all", description="'all', 'test', 'val', or 'train'")


class BusinessSimulationRequest(BaseModel):
    budget: float = Field(default=15000.0, ge=0)
    intervention_cost: float = Field(default=15.0, gt=0)
    customer_ltv: float = Field(default=350.0, gt=0)
    max_customers: int | None = Field(default=None, ge=1)
    offer_name: str = Field(default="Simulated Retention Call + Loyalty Offer")
    split_filter: str = Field(default="test")


class SegmentationThresholdRequest(BaseModel):
    uplift_pos_threshold: float = Field(default=0.005, ge=0.0, le=0.5)
    uplift_neg_threshold: float = Field(default=0.005, ge=0.0, le=0.5)
    high_risk_threshold: float = Field(default=0.05, ge=0.0, le=1.0)
