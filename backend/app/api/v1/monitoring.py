"""Model monitoring endpoints: data drift, prediction shift, and performance history."""

from fastapi import APIRouter, Depends, HTTPException
import numpy as np
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.entities import EvaluationMetric, ModelVersion, PredictionHistory
from app.services.ml_store import ArtifactNotReadyError, get_ml_store

router = APIRouter(prefix="/monitoring", tags=["monitoring"])


@router.get("/status")
def get_monitoring_status(db: Session = Depends(get_db)):
    store = get_ml_store()
    try:
        summary = store.get_summary()
        insights = store.get_insights()
    except ArtifactNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    # Prediction & uplift distribution comparison: dev (train+val) vs test
    dev = insights[insights["split"].isin(["train", "val"])]
    test = insights[insights["split"] == "test"]

    p_bins = np.linspace(0, 0.25, 11)
    d_cnt, _ = np.histogram(np.clip(dev["churn_probability"], 0, 0.25), bins=p_bins)
    t_cnt, _ = np.histogram(np.clip(test["churn_probability"], 0, 0.25), bins=p_bins)
    pred_distribution = [
        {
            "bucket": f"{p_bins[i]*100:.1f}-{p_bins[i+1]*100:.1f}%",
            "dev_share": round(float(d_cnt[i] / max(len(dev), 1)), 4),
            "test_share": round(float(t_cnt[i] / max(len(test), 1)), 4),
        }
        for i in range(len(d_cnt))
    ]

    # Model performance history from PostgreSQL
    mvs = db.query(ModelVersion).order_by(ModelVersion.created_at.desc()).all()
    history = []
    for mv in mvs:
        test_m = (
            db.query(EvaluationMetric)
            .filter(EvaluationMetric.model_version_id == mv.id, EvaluationMetric.split == "test")
            .first()
        )
        history.append({
            "model_name": mv.model_name,
            "model_family": mv.model_family,
            "version": mv.version,
            "is_active": mv.is_active,
            "roc_auc": test_m.roc_auc if test_m else None,
            "qini_coefficient": test_m.qini_coefficient if test_m else None,
            "created_at": mv.created_at.isoformat() if mv.created_at else None,
        })

    recent_inferences = db.query(PredictionHistory).count()
    return {
        "monitoring": summary["monitoring_baseline"],
        "prediction_distribution": pred_distribution,
        "model_history": history,
        "live_inference_count": recent_inferences,
    }
