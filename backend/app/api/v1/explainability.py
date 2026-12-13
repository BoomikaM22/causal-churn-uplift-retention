"""Explainable AI endpoints: separate global/local SHAP for churn and CATE drivers."""

from fastapi import APIRouter, HTTPException
import numpy as np

from app.ml.explainability import compute_individual_cate_explanation, compute_individual_churn_shap
from app.ml.preprocessing import prepare_inference_frame
from app.services.ml_store import ArtifactNotReadyError, get_ml_store

router = APIRouter(prefix="/explainability", tags=["explainability"])


@router.get("/global")
def get_global_explainability():
    store = get_ml_store()
    try:
        summary = store.get_summary()
    except ArtifactNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "churn_shap": summary["global_churn_shap"],
        "causal_feature_importance": summary["causal_forest_details"]["causal_feature_importance"],
        "cate_surrogate": summary["cate_explainability"],
        "methodological_guardrails": [
            "Churn SHAP explains baseline churn risk P(Y=1|X); it does NOT identify causal treatment responsiveness.",
            "Causal Forest feature importance and CATE Surrogate SHAP identify covariates driving treatment effect heterogeneity tau(X).",
            "All features (PC1..PC159, FACTOR1..FACTOR18) are anonymized representations from the Orange Belgium benchmark (CC BY-NC-ND 4.0).",
        ],
    }


@router.get("/customer/{customer_index}")
def get_customer_explainability(customer_index: int):
    store = get_ml_store()
    if not store.is_ready():
        raise HTTPException(status_code=503, detail="Trained model artifacts are not ready.")

    summary = store.get_summary()
    raw_df = store.get_dataset()
    insights = store.get_insights()
    pc_cols, factor_cols = store.get_active_columns()
    feature_cols = pc_cols + factor_cols

    match = raw_df[raw_df["customer_index"] == customer_index]
    if match.empty:
        raise HTTPException(status_code=404, detail=f"Customer {customer_index} not found.")

    row_ins = insights[insights["customer_index"] == customer_index].iloc[0]
    rec_dict = match.iloc[0][feature_cols].to_dict()
    X_row = prepare_inference_frame([rec_dict], pc_cols, factor_cols)

    best_churn_key = summary["best_churn_model"]
    churn_art = store.load_artifact(f"churn_{best_churn_key}.joblib")
    cf_art = store.load_artifact("uplift_causal_forest_dml.joblib")
    cate_surr = store.load_artifact("cate_surrogate_explainer.joblib")

    churn_shap = compute_individual_churn_shap(
        churn_pipeline=churn_art["pipeline"],
        X_row=X_row,
        X_background=raw_df[feature_cols].iloc[:200],
        pc_cols=pc_cols,
        factor_cols=factor_cols,
        top_k=12,
    )
    X_trans = np.asarray(cf_art["preprocessor"].transform(X_row), dtype=np.float64)
    cate_shap = compute_individual_cate_explanation(
        surrogate_model=cate_surr["surrogate_model"],
        x_trans_row=X_trans,
        feature_names=cate_surr["feature_names"],
        top_k=12,
    )

    return {
        "customer_index": customer_index,
        "churn_probability": round(float(row_ins["churn_probability"]), 5),
        "retention_uplift": round(float(row_ins["retention_uplift"]), 5),
        "ci_lower": round(float(row_ins["ci_lower"]), 5),
        "ci_upper": round(float(row_ins["ci_upper"]), 5),
        "segment": str(row_ins["segment"]),
        "why_churn_risk": churn_shap,
        "why_intervention_effect": cate_shap,
    }
