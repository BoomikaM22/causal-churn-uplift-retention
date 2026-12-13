"""Model Laboratory endpoints: model registry, comparison metrics, activation, and retraining."""

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.entities import EvaluationMetric, ModelVersion
from app.schemas.api import TrainModelsRequest
from app.services.ml_store import ArtifactNotReadyError, get_ml_store

router = APIRouter(prefix="/models", tags=["models"])


def _run_retraining_task() -> None:
    from scripts.train_pipeline import main as train_main

    train_main()
    get_ml_store().invalidate()


@router.get("")
def list_models(db: Session = Depends(get_db)):
    store = get_ml_store()
    try:
        summary = store.get_summary()
    except ArtifactNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    db_versions = {
        mv.model_name: {"id": mv.id, "is_active": mv.is_active, "created_at": mv.created_at.isoformat()}
        for mv in db.query(ModelVersion).all()
    }

    churn_list = []
    for k, m in summary["churn_models"].items():
        meta = db_versions.get(k, {})
        churn_list.append({**m, "db_id": meta.get("id"), "is_active": meta.get("is_active", k == summary["best_churn_model"])})

    uplift_list = []
    for k, m in summary["uplift_models"].items():
        meta = db_versions.get(k, {})
        uplift_list.append({**m, "db_id": meta.get("id"), "is_active": meta.get("is_active", k == "causal_forest_dml")})

    return {
        "best_churn_model": summary["best_churn_model"],
        "best_uplift_model": summary["best_uplift_model"],
        "churn_models": churn_list,
        "uplift_models": uplift_list,
        "evaluation_note": (
            "Model selection uses 5-fold stratified OOF CV on the 80% dev pool; test metrics are measured on the untouched 20% holdout set. "
            "High ROC-AUC on churn prediction does NOT prove causal treatment effectiveness."
        ),
    }


@router.post("/train")
def trigger_model_training(req: TrainModelsRequest, background_tasks: BackgroundTasks):
    background_tasks.add_task(_run_retraining_task)
    return {
        "status": "scheduled",
        "message": "Full training pipeline scheduled in background.",
        "cv_folds": req.cv_folds,
        "random_state": req.random_state,
    }


@router.post("/{model_name}/activate")
def activate_model(model_name: str, db: Session = Depends(get_db)):
    mv = db.query(ModelVersion).filter(ModelVersion.model_name == model_name).first()
    if mv is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found in registry.")
    same_family = db.query(ModelVersion).filter(ModelVersion.model_family == mv.model_family).all()
    for row in same_family:
        row.is_active = row.model_name == model_name
    db.commit()
    return {"status": "activated", "model_name": model_name, "model_family": mv.model_family}
