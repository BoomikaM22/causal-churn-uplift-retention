"""Persistence tests for ORM schema, model artifact reload, and causal estimation invariants."""

from pathlib import Path
import joblib
import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import get_settings
from app.core.database import Base
from app.models.entities import DatasetMetadata, ModelVersion, PredictionHistory


def test_orm_schema_roundtrip_isolated_db():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    db = Session()
    try:
        ds = DatasetMetadata(
            name="Test Dataset",
            source_file="test.csv",
            row_count=100,
            feature_count=178,
            treatment_rate=0.75,
            churn_rate=0.034,
            control_churn_rate=0.036,
            treated_churn_rate=0.033,
            constant_columns=["PC160", "FACTOR3"],
            validation_report={"valid": True},
        )
        mv = ModelVersion(
            model_name="causal_forest_dml",
            model_family="causal",
            version="1.0.0",
            is_active=True,
            hyperparameters={"cv": 5},
            artifact_path="models/uplift_causal_forest_dml.joblib",
        )
        ph = PredictionHistory(
            customer_index=1,
            request_payload={"customer_index": 1},
            churn_probability=0.032,
            retention_uplift=0.011,
            segment="Persuadables",
            recommended_action="Target: Retention Call",
            latency_ms=12.5,
        )
        db.add_all([ds, mv, ph])
        db.commit()

        assert db.query(DatasetMetadata).count() == 1
        assert db.query(ModelVersion).filter(ModelVersion.is_active.is_(True)).first().model_name == "causal_forest_dml"
        assert db.query(PredictionHistory).first().segment == "Persuadables"
    finally:
        db.close()


def test_saved_model_artifacts_reload_and_predict():
    settings = get_settings()
    models_dir = Path(settings.models_dir)
    cf_path = models_dir / "uplift_causal_forest_dml.joblib"
    lgb_path = models_dir / "churn_lightgbm.joblib"
    if not cf_path.exists() or not lgb_path.exists():
        pytest.skip("Model artifacts not generated yet.")

    cf_art = joblib.load(cf_path)
    lgb_art = joblib.load(lgb_path)
    assert "model" in cf_art and "preprocessor" in cf_art
    assert "pipeline" in lgb_art

    # Verify causal forest effect_interval returns lower <= effect <= upper
    n_features = len(cf_art["feature_names"])
    X_dummy = np.zeros((2, n_features), dtype=np.float64)
    eff = cf_art["model"].effect(X_dummy).ravel()
    lo, hi = cf_art["model"].effect_interval(X_dummy, alpha=0.05)
    assert np.all(lo.ravel() <= eff + 1e-9)
    assert np.all(eff <= hi.ravel() + 1e-9)
