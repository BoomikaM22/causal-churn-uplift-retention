"""Reports & export endpoints: CSV predictions, recommendations, JSON evaluation, and PDF reports."""

import json
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from app.ml.optimizer import build_customer_recommendations
from app.ml.reports import dataframe_to_csv_bytes, generate_executive_pdf_report
from app.services.ml_store import ArtifactNotReadyError, get_ml_store

router = APIRouter(prefix="/reports", tags=["reports"])


@router.get("/predictions.csv")
def export_predictions_csv(split: str = Query(default="all")):
    store = get_ml_store()
    try:
        df = store.get_insights().copy()
    except ArtifactNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if split in {"train", "val", "test"}:
        df = df[df["split"] == split]

    cols = [
        "customer_index", "split", "t", "y", "churn_probability", "p_churn_control",
        "p_churn_treatment", "propensity_score", "ite_churn", "retention_uplift",
        "ci_lower", "ci_upper", "std_error", "responsiveness_score", "segment",
    ]
    csv_bytes = dataframe_to_csv_bytes(df[cols])
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=customer_churn_causal_predictions.csv"},
    )


@router.get("/recommendations.csv")
def export_recommendations_csv(
    budget: float = Query(default=15000.0, ge=0),
    intervention_cost: float = Query(default=15.0, gt=0),
    customer_ltv: float = Query(default=350.0, gt=0),
):
    store = get_ml_store()
    try:
        df = store.get_insights().copy()
    except ArtifactNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    rec_df = build_customer_recommendations(
        df, budget=budget, intervention_cost=intervention_cost, customer_ltv=customer_ltv
    )
    cols = [
        "priority_rank", "customer_index", "split", "segment", "churn_probability",
        "retention_uplift", "expected_retention_benefit", "net_expected_value",
        "is_targeted", "recommended_action",
    ]
    csv_bytes = dataframe_to_csv_bytes(rec_df[cols])
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=retention_campaign_recommendations.csv"},
    )


@router.get("/evaluation.json")
def export_evaluation_json():
    store = get_ml_store()
    try:
        summary = store.get_summary()
    except ArtifactNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    payload = json.dumps(summary, indent=2).encode("utf-8")
    return Response(
        content=payload,
        media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=model_evaluation_report.json"},
    )


@router.get("/executive.pdf")
def export_executive_pdf():
    store = get_ml_store()
    try:
        summary = store.get_summary()
        insights = store.get_insights()
    except ArtifactNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    vr = summary["validation_report"]
    persuadables_cnt = int((insights["segment"] == "Persuadables").sum())
    summary_data = {
        "total_customers": vr["row_count"],
        "churn_rate": vr["churn_rate"],
        "treatment_rate": vr["treatment_rate"],
        "ate_uplift": summary["causal_forest_details"]["ate_uplift"],
        "persuadables_count": persuadables_cnt,
    }
    churn_models = [
        {"model_name": k, "display_name": v["display_name"], **v["test"]}
        for k, v in summary["churn_models"].items()
    ]
    uplift_models = [
        {"model_name": k, "display_name": v["display_name"], **v["test"]}
        for k, v in summary["uplift_models"].items()
    ]
    total = max(len(insights), 1)
    seg_summary = []
    for seg in ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"]:
        sub = insights[insights["segment"] == seg]
        seg_summary.append({
            "segment": seg,
            "count": int(len(sub)),
            "share": float(len(sub) / total),
            "avg_churn_prob": float(sub["churn_probability"].mean()) if len(sub) else 0.0,
            "avg_retention_uplift": float(sub["retention_uplift"].mean()) if len(sub) else 0.0,
        })

    pdf_bytes = generate_executive_pdf_report(
        summary_data=summary_data,
        churn_models=churn_models,
        uplift_models=uplift_models,
        segment_summary=seg_summary,
        policy_comparison=summary["test_policy_comparison"],
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=causal_churn_executive_report.pdf"},
    )
