"""SQLAlchemy ORM entities matching the PostgreSQL database schema."""

from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class DatasetMetadata(Base):
    __tablename__ = "dataset_metadata"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    source_file: Mapped[str] = mapped_column(String(512), nullable=False)
    row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    feature_count: Mapped[int] = mapped_column(Integer, nullable=False)
    treatment_rate: Mapped[float] = mapped_column(Float, nullable=False)
    churn_rate: Mapped[float] = mapped_column(Float, nullable=False)
    control_churn_rate: Mapped[float] = mapped_column(Float, nullable=False)
    treated_churn_rate: Mapped[float] = mapped_column(Float, nullable=False)
    constant_columns: Mapped[list] = mapped_column(JSON, default=list)
    validation_report: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class Customer(Base):
    __tablename__ = "customers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_index: Mapped[int] = mapped_column(Integer, unique=True, index=True, nullable=False)
    split: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    t: Mapped[int] = mapped_column(Integer, nullable=False)
    y: Mapped[int] = mapped_column(Integer, nullable=False)
    pc_features: Mapped[dict] = mapped_column(JSON, nullable=False)
    factor_features: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    predictions: Mapped[list["PredictionResult"]] = relationship(back_populates="customer")
    treatment_effects: Mapped[list["TreatmentEffectEstimate"]] = relationship(back_populates="customer")
    recommendations: Mapped[list["RetentionRecommendation"]] = relationship(back_populates="customer")


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    model_family: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    version: Mapped[str] = mapped_column(String(32), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    hyperparameters: Mapped[dict] = mapped_column(JSON, default=dict)
    artifact_path: Mapped[str] = mapped_column(String(512), nullable=False)
    training_time_sec: Mapped[float] = mapped_column(Float, default=0.0)
    train_samples: Mapped[int] = mapped_column(Integer, default=0)
    test_samples: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    metrics: Mapped[list["EvaluationMetric"]] = relationship(back_populates="model_version")


class EvaluationMetric(Base):
    __tablename__ = "evaluation_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"), index=True)
    split: Mapped[str] = mapped_column(String(32), nullable=False)

    # Conventional churn classification metrics
    accuracy: Mapped[float | None] = mapped_column(Float, nullable=True)
    precision: Mapped[float | None] = mapped_column(Float, nullable=True)
    recall: Mapped[float | None] = mapped_column(Float, nullable=True)
    f1_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    roc_auc: Mapped[float | None] = mapped_column(Float, nullable=True)
    pr_auc: Mapped[float | None] = mapped_column(Float, nullable=True)
    brier_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    ece: Mapped[float | None] = mapped_column(Float, nullable=True)
    confusion_matrix: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    # Uplift & causal evaluation metrics
    qini_coefficient: Mapped[float | None] = mapped_column(Float, nullable=True)
    auuc: Mapped[float | None] = mapped_column(Float, nullable=True)
    uplift_at_10: Mapped[float | None] = mapped_column(Float, nullable=True)
    uplift_at_20: Mapped[float | None] = mapped_column(Float, nullable=True)
    uplift_at_30: Mapped[float | None] = mapped_column(Float, nullable=True)
    uplift_at_50: Mapped[float | None] = mapped_column(Float, nullable=True)
    ate_estimate: Mapped[float | None] = mapped_column(Float, nullable=True)
    ate_ci_lower: Mapped[float | None] = mapped_column(Float, nullable=True)
    ate_ci_upper: Mapped[float | None] = mapped_column(Float, nullable=True)
    dr_policy_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    extra_curves: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    model_version: Mapped["ModelVersion"] = relationship(back_populates="metrics")


class PredictionResult(Base):
    __tablename__ = "prediction_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"), index=True)
    churn_probability: Mapped[float] = mapped_column(Float, nullable=False)
    risk_tier: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    predicted_label: Mapped[int] = mapped_column(Integer, nullable=False)
    model_scores: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    customer: Mapped["Customer"] = relationship(back_populates="predictions")


class TreatmentEffectEstimate(Base):
    __tablename__ = "treatment_effect_estimates"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"), index=True)
    propensity_score: Mapped[float] = mapped_column(Float, nullable=False)
    p_churn_control: Mapped[float] = mapped_column(Float, nullable=False)
    p_churn_treatment: Mapped[float] = mapped_column(Float, nullable=False)
    ite_churn: Mapped[float] = mapped_column(Float, nullable=False)
    retention_uplift: Mapped[float] = mapped_column(Float, nullable=False)
    ci_lower: Mapped[float] = mapped_column(Float, nullable=False)
    ci_upper: Mapped[float] = mapped_column(Float, nullable=False)
    std_error: Mapped[float] = mapped_column(Float, nullable=False)
    segment: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    customer: Mapped["Customer"] = relationship(back_populates="treatment_effects")


class CampaignConfiguration(Base):
    __tablename__ = "campaign_configurations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    budget: Mapped[float] = mapped_column(Float, nullable=False)
    intervention_cost: Mapped[float] = mapped_column(Float, nullable=False)
    customer_ltv: Mapped[float] = mapped_column(Float, nullable=False)
    target_fraction: Mapped[float] = mapped_column(Float, nullable=False)
    strategy: Mapped[str] = mapped_column(String(32), nullable=False)
    notes: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class RetentionRecommendation(Base):
    __tablename__ = "retention_recommendations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    campaign_id: Mapped[int | None] = mapped_column(ForeignKey("campaign_configurations.id"), nullable=True)
    segment: Mapped[str] = mapped_column(String(32), nullable=False)
    priority_rank: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    expected_incremental_benefit: Mapped[float] = mapped_column(Float, nullable=False)
    net_expected_value: Mapped[float] = mapped_column(Float, nullable=False)
    recommended_action: Mapped[str] = mapped_column(String(128), nullable=False)
    is_targeted: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    customer: Mapped["Customer"] = relationship(back_populates="recommendations")


class PredictionHistory(Base):
    __tablename__ = "prediction_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    request_payload: Mapped[dict] = mapped_column(JSON, default=dict)
    churn_probability: Mapped[float] = mapped_column(Float, nullable=False)
    retention_uplift: Mapped[float] = mapped_column(Float, nullable=False)
    segment: Mapped[str] = mapped_column(String(32), nullable=False)
    recommended_action: Mapped[str] = mapped_column(String(128), nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
