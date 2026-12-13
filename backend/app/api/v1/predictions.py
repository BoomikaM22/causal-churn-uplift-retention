"""Individual and batch churn + causal treatment-effect prediction endpoints."""

import time
from fastapi import APIRouter, Depends, HTTPException
import numpy as np
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.ml.explainability import compute_individual_cate_explanation, compute_individual_churn_shap
from app.ml.optimizer import RECOMMENDED_ACTIONS
from app.ml.preprocessing import prepare_inference_frame
from app.ml.segmentation import classify_customer_segment
from app.models.entities import PredictionHistory
from app.schemas.api import BatchPredictRequest, PredictCustomerRequest
from app.services.ml_store import ArtifactNotReadyError, get_ml_store

router = APIRouter(prefix="/predictions", tags=["predictions"])


@router.post("/churn")
def predict_single_customer(req: PredictCustomerRequest, db: Session = Depends(get_db)):
    t0 = time.perf_counter()
    store = get_ml_store()
    if not store.is_ready():
        raise HTTPException(status_code=503, detail="Trained model artifacts are not ready.")

    summary = store.get_summary()
    raw_df = store.get_dataset()
    pc_cols, factor_cols = store.get_active_columns()
    feature_cols = pc_cols + factor_cols

    # Base record: either existing customer or median/mode prototype merged with user overrides
    if req.customer_index is not None:
        match = raw_df[raw_df["customer_index"] == req.customer_index]
        if match.empty:
            raise HTTPException(status_code=404, detail=f"Customer {req.customer_index} not found.")
        base_record = match.iloc[0][feature_cols].to_dict()
    else:
        base_record = {c: float(raw_df[c].median()) for c in pc_cols}
        for c in factor_cols:
            base_record[c] = str(raw_df[c].mode().iloc[0])

    merged_record = {**base_record, **(req.features or {})}
    X_row = prepare_inference_frame([merged_record], pc_cols, factor_cols)

    # 1. Predictions across all 4 conventional churn models
    churn_probs: dict[str, float] = {}
    best_churn_key = summary["best_churn_model"]
    best_churn_artifact = None
    for mkey in ["logistic_regression", "random_forest", "xgboost", "lightgbm"]:
        art = store.load_artifact(f"churn_{mkey}.joblib")
        prob = float(art["pipeline"].predict_proba(X_row)[0, 1])
        churn_probs[mkey] = round(prob, 5)
        if mkey == best_churn_key:
            best_churn_artifact = art

    primary_churn_prob = churn_probs[best_churn_key]
    risk_tier = "High" if primary_churn_prob >= 0.08 else ("Medium" if primary_churn_prob >= 0.035 else "Low")

    # 2. Causal Forest & Nuisance Estimates
    cf_art = store.load_artifact("uplift_causal_forest_dml.joblib")
    nuis_art = store.load_artifact("nuisance_bundle.joblib")
    prep = cf_art["preprocessor"]
    X_trans = np.asarray(prep.transform(X_row), dtype=np.float64)

    cf_model = cf_art["model"]
    tau_churn = float(cf_model.effect(X_trans).ravel()[0])
    ci_l, ci_h = cf_model.effect_interval(X_trans, alpha=0.05)
    u_ci_lower = float(-np.atleast_1d(ci_h)[0])
    u_ci_upper = float(-np.atleast_1d(ci_l)[0])
    se = max((u_ci_upper - u_ci_lower) / (2.0 * 1.95996), 1e-4)
    retention_uplift = -tau_churn

    propensity = float(np.clip(nuis_art["propensity_model"].predict_proba(X_trans)[0, 1], 0.05, 0.95))
    mu0, mu1 = nuis_art["t_nuisance"].predict_mu(X_trans)
    p_ctrl = float(mu0[0])
    p_trt = float(mu1[0])

    seg_info = classify_customer_segment(
        retention_uplift=retention_uplift,
        baseline_churn_prob=p_ctrl,
        std_error=se,
    )
    segment = seg_info["segment"]
    expected_benefit = retention_uplift * req.customer_ltv
    net_val = expected_benefit - req.intervention_cost
    if segment == "Sleeping Dogs":
        action = RECOMMENDED_ACTIONS["Sleeping Dogs"]
    elif net_val > 0 and segment == "Persuadables":
        action = "Target: Retention Call"
    else:
        action = RECOMMENDED_ACTIONS.get(segment, "No Intervention Needed")

    # 3. Local SHAP for churn + CATE surrogate SHAP
    bg_sample = raw_df[feature_cols].iloc[:200]
    churn_shap = compute_individual_churn_shap(
        churn_pipeline=best_churn_artifact["pipeline"],
        X_row=X_row,
        X_background=bg_sample,
        pc_cols=pc_cols,
        factor_cols=factor_cols,
        top_k=10,
    )
    cate_surr = store.load_artifact("cate_surrogate_explainer.joblib")
    cate_shap = compute_individual_cate_explanation(
        surrogate_model=cate_surr["surrogate_model"],
        x_trans_row=X_trans,
        feature_names=cate_surr["feature_names"],
        top_k=10,
    )

    latency_ms = (time.perf_counter() - t0) * 1000.0
    db.add(
        PredictionHistory(
            customer_index=req.customer_index,
            request_payload={"customer_index": req.customer_index, "override_keys": list((req.features or {}).keys())},
            churn_probability=primary_churn_prob,
            retention_uplift=retention_uplift,
            segment=segment,
            recommended_action=action,
            latency_ms=round(latency_ms, 2),
        )
    )
    db.commit()

    return {
        "customer_index": req.customer_index,
        "best_churn_model": best_churn_key,
        "churn_probability": round(primary_churn_prob, 5),
        "risk_tier": risk_tier,
        "model_probabilities": churn_probs,
        "causal_estimates": {
            "propensity_score": round(propensity, 5),
            "p_churn_control": round(p_ctrl, 5),
            "p_churn_treatment": round(p_trt, 5),
            "ite_churn": round(tau_churn, 5),
            "retention_uplift": round(retention_uplift, 5),
            "ci_lower": round(u_ci_lower, 5),
            "ci_upper": round(u_ci_upper, 5),
            "std_error": round(se, 5),
            "responsiveness_score": round(seg_info["responsiveness_score"], 2),
            "prob_positive_uplift": round(seg_info["prob_positive_uplift"], 4),
        },
        "segmentation": seg_info,
        "retention_decision": {
            "expected_retention_benefit": round(expected_benefit, 2),
            "intervention_cost": round(req.intervention_cost, 2),
            "net_expected_value": round(net_val, 2),
            "recommended_action": action,
        },
        "churn_shap": churn_shap,
        "cate_explanation": cate_shap,
        "latency_ms": round(latency_ms, 2),
    }


@router.post("/batch")
def predict_batch(req: BatchPredictRequest):
    store = get_ml_store()
    if not store.is_ready():
        raise HTTPException(status_code=503, detail="Trained model artifacts are not ready.")

    summary = store.get_summary()
    pc_cols, factor_cols = store.get_active_columns()
    best_churn_key = summary["best_churn_model"]
    churn_art = store.load_artifact(f"churn_{best_churn_key}.joblib")
    cf_art = store.load_artifact("uplift_causal_forest_dml.joblib")
    nuis_art = store.load_artifact("nuisance_bundle.joblib")

    X_df = prepare_inference_frame(req.records, pc_cols, factor_cols)
    probs = churn_art["pipeline"].predict_proba(X_df)[:, 1]
    X_trans = np.asarray(cf_art["preprocessor"].transform(X_df), dtype=np.float64)
    uplifts = -cf_art["model"].effect(X_trans).ravel()
    ci_l, ci_h = cf_art["model"].effect_interval(X_trans, alpha=0.05)
    mu0, mu1 = nuis_art["t_nuisance"].predict_mu(X_trans)

    out = []
    for i in range(len(X_df)):
        u = float(uplifts[i])
        se = max((float(-ci_l.ravel()[i]) - float(-ci_h.ravel()[i])) / (2.0 * 1.96), 1e-4)
        seg = classify_customer_segment(u, float(mu0[i]), se)
        out.append({
            "row_index": i,
            "churn_probability": round(float(probs[i]), 5),
            "retention_uplift": round(u, 5),
            "p_churn_control": round(float(mu0[i]), 5),
            "p_churn_treatment": round(float(mu1[i]), 5),
            "segment": seg["segment"],
            "responsiveness_score": round(seg["responsiveness_score"], 2),
        })
    return {"count": len(out), "predictions": out}


@router.get("/history")
def get_prediction_history(limit: int = 50, db: Session = Depends(get_db)):
    rows = db.query(PredictionHistory).order_by(PredictionHistory.id.desc()).limit(limit).all()
    return {
        "items": [
            {
                "id": r.id,
                "customer_index": r.customer_index,
                "churn_probability": r.churn_probability,
                "retention_uplift": r.retention_uplift,
                "segment": r.segment,
                "recommended_action": r.recommended_action,
                "latency_ms": r.latency_ms,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]
    }
