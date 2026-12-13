"""Customer analytics, filtering, segmentation overview, and individual profile endpoints."""

from fastapi import APIRouter, HTTPException, Query
import numpy as np

from app.services.ml_store import ArtifactNotReadyError, get_ml_store

router = APIRouter(prefix="/customers", tags=["customers"])


@router.get("")
def list_customers(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=5, le=200),
    segment: str | None = Query(default=None),
    split: str | None = Query(default=None),
    risk_tier: str | None = Query(default=None),
    search: str | None = Query(default=None),
    sort_by: str = Query(default="retention_uplift"),
    sort_dir: str = Query(default="desc"),
):
    store = get_ml_store()
    try:
        df = store.get_insights().copy()
    except ArtifactNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    # Compute risk tier consistently
    df["risk_tier"] = np.where(
        df["churn_probability"] >= 0.08,
        "High",
        np.where(df["churn_probability"] >= 0.035, "Medium", "Low"),
    )

    if segment and segment != "All":
        df = df[df["segment"] == segment]
    if split and split != "all":
        df = df[df["split"] == split]
    if risk_tier and risk_tier != "All":
        df = df[df["risk_tier"] == risk_tier]
    if search:
        s = search.strip()
        if s.isdigit():
            df = df[df["customer_index"].astype(str).str.contains(s)]
        else:
            df = df[df["segment"].str.contains(s, case=False)]

    allowed_sort = {
        "customer_index",
        "churn_probability",
        "retention_uplift",
        "responsiveness_score",
        "propensity_score",
        "p_churn_control",
        "p_churn_treatment",
    }
    col = sort_by if sort_by in allowed_sort else "retention_uplift"
    df = df.sort_values(by=col, ascending=(sort_dir.lower() == "asc"))

    total = int(len(df))
    start = (page - 1) * page_size
    end = start + page_size
    page_df = df.iloc[start:end]

    items = [
        {
            "customer_index": int(r["customer_index"]),
            "split": str(r["split"]),
            "t": int(r["t"]),
            "y": int(r["y"]),
            "churn_probability": round(float(r["churn_probability"]), 5),
            "risk_tier": str(r["risk_tier"]),
            "p_churn_control": round(float(r["p_churn_control"]), 5),
            "p_churn_treatment": round(float(r["p_churn_treatment"]), 5),
            "propensity_score": round(float(r["propensity_score"]), 5),
            "ite_churn": round(float(r["ite_churn"]), 5),
            "retention_uplift": round(float(r["retention_uplift"]), 5),
            "ci_lower": round(float(r["ci_lower"]), 5),
            "ci_upper": round(float(r["ci_upper"]), 5),
            "std_error": round(float(r["std_error"]), 5),
            "responsiveness_score": round(float(r["responsiveness_score"]), 2),
            "segment": str(r["segment"]),
        }
        for _, r in page_df.iterrows()
    ]

    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": max(1, (total + page_size - 1) // page_size),
        "items": items,
    }


@router.get("/segments/summary")
def get_segment_summary():
    store = get_ml_store()
    try:
        df = store.get_insights()
    except ArtifactNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    total = max(len(df), 1)
    order = ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"]
    rows = []
    for seg in order:
        sub = df[df["segment"] == seg]
        if len(sub) == 0:
            rows.append({
                "segment": seg,
                "count": 0,
                "share": 0.0,
                "avg_churn_prob": 0.0,
                "avg_retention_uplift": 0.0,
                "avg_responsiveness": 0.0,
                "observed_churn_rate": 0.0,
            })
        else:
            rows.append({
                "segment": seg,
                "count": int(len(sub)),
                "share": round(float(len(sub) / total), 5),
                "avg_churn_prob": round(float(sub["churn_probability"].mean()), 5),
                "avg_retention_uplift": round(float(sub["retention_uplift"].mean()), 5),
                "avg_responsiveness": round(float(sub["responsiveness_score"].mean()), 2),
                "observed_churn_rate": round(float(sub["y"].mean()), 5),
            })
    return {"total_customers": int(len(df)), "segments": rows}


@router.get("/{customer_index}")
def get_customer_profile(customer_index: int):
    store = get_ml_store()
    try:
        insights = store.get_insights()
        raw_df = store.get_dataset()
    except ArtifactNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    row_match = insights[insights["customer_index"] == customer_index]
    if row_match.empty:
        raise HTTPException(status_code=404, detail=f"Customer {customer_index} not found.")
    r = row_match.iloc[0]

    raw_row = raw_df[raw_df["customer_index"] == customer_index].iloc[0]
    pc_preview = {f"PC{i}": round(float(raw_row[f"PC{i}"]), 4) for i in range(1, 21)}
    factor_preview = {f"FACTOR{i}": str(raw_row[f"FACTOR{i}"]) for i in range(1, 19)}

    risk_tier = "High" if r["churn_probability"] >= 0.08 else ("Medium" if r["churn_probability"] >= 0.035 else "Low")
    return {
        "customer_index": int(r["customer_index"]),
        "split": str(r["split"]),
        "observed_treatment": int(r["t"]),
        "observed_churn": int(r["y"]),
        "churn_probability": round(float(r["churn_probability"]), 5),
        "risk_tier": risk_tier,
        "model_probabilities": {
            "logistic_regression": round(float(r["prob_logistic_regression"]), 5),
            "random_forest": round(float(r["prob_random_forest"]), 5),
            "xgboost": round(float(r["prob_xgboost"]), 5),
            "lightgbm": round(float(r["prob_lightgbm"]), 5),
        },
        "causal_estimates": {
            "propensity_score": round(float(r["propensity_score"]), 5),
            "p_churn_control": round(float(r["p_churn_control"]), 5),
            "p_churn_treatment": round(float(r["p_churn_treatment"]), 5),
            "ite_churn": round(float(r["ite_churn"]), 5),
            "retention_uplift": round(float(r["retention_uplift"]), 5),
            "ci_lower": round(float(r["ci_lower"]), 5),
            "ci_upper": round(float(r["ci_upper"]), 5),
            "std_error": round(float(r["std_error"]), 5),
            "prob_positive_uplift": round(float(r["prob_positive_uplift"]), 4),
            "responsiveness_score": round(float(r["responsiveness_score"]), 2),
        },
        "uplift_model_comparison": {
            "s_learner": round(float(r["s_learner_uplift"]), 5),
            "t_learner": round(float(r["t_learner_uplift"]), 5),
            "x_learner": round(float(r["x_learner_uplift"]), 5),
            "uplift_random_forest": round(float(r["uplift_rf_uplift"]), 5),
            "causal_forest_dml": round(float(r["retention_uplift"]), 5),
        },
        "segment": str(r["segment"]),
        "top_pc_features": pc_preview,
        "factor_features": factor_preview,
    }
