"""Retention optimization and budget-constrained customer prioritization endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.ml.optimizer import build_customer_recommendations, compare_targeting_policies
from app.models.entities import CampaignConfiguration
from app.schemas.api import RetentionOptimizeRequest
from app.services.ml_store import ArtifactNotReadyError, get_ml_store

router = APIRouter(prefix="/retention", tags=["retention"])


@router.get("/recommendations")
def get_default_recommendations(
    budget: float = Query(default=15000.0, ge=0),
    intervention_cost: float = Query(default=15.0, gt=0),
    customer_ltv: float = Query(default=350.0, gt=0),
    split: str = Query(default="all"),
    limit: int = Query(default=100, ge=10, le=500),
):
    return _compute_optimization(
        budget=budget,
        intervention_cost=intervention_cost,
        customer_ltv=customer_ltv,
        min_net_value=0.0,
        max_customers=None,
        split_filter=split,
        limit=limit,
    )


@router.post("/optimize")
def optimize_retention_campaign(req: RetentionOptimizeRequest, db: Session = Depends(get_db)):
    result = _compute_optimization(
        budget=req.budget,
        intervention_cost=req.intervention_cost,
        customer_ltv=req.customer_ltv,
        min_net_value=req.min_net_value,
        max_customers=req.max_customers,
        split_filter=req.split_filter,
        limit=100,
    )
    db.add(
        CampaignConfiguration(
            name=f"Policy Optimization (${req.budget:,.0f})",
            budget=req.budget,
            intervention_cost=req.intervention_cost,
            customer_ltv=req.customer_ltv,
            target_fraction=result["policy_comparison"]["policies"]["causal_uplift"]["target_fraction"],
            strategy="causal_uplift",
            notes=f"Split filter: {req.split_filter}",
        )
    )
    db.commit()
    return result


def _compute_optimization(
    budget: float,
    intervention_cost: float,
    customer_ltv: float,
    min_net_value: float,
    max_customers: int | None,
    split_filter: str,
    limit: int,
) -> dict:
    store = get_ml_store()
    try:
        df = store.get_insights().copy()
    except ArtifactNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if split_filter in {"train", "val", "test"}:
        df = df[df["split"] == split_filter].reset_index(drop=True)

    rec_df = build_customer_recommendations(
        df,
        budget=budget,
        intervention_cost=intervention_cost,
        customer_ltv=customer_ltv,
        min_net_value=min_net_value,
    )
    if max_customers is not None:
        targeted_idx = rec_df.index[rec_df["is_targeted"]].tolist()
        if len(targeted_idx) > max_customers:
            rec_df.loc[targeted_idx[max_customers:], "is_targeted"] = False

    policy_cmp = compare_targeting_policies(
        y_churn=df["y"].to_numpy(dtype=int),
        t=df["t"].to_numpy(dtype=int),
        propensity=df["propensity_score"].to_numpy(dtype=float),
        mu0_churn=df["p_churn_control"].to_numpy(dtype=float),
        mu1_churn=df["p_churn_treatment"].to_numpy(dtype=float),
        churn_prob=df["churn_probability"].to_numpy(dtype=float),
        retention_uplift=df["retention_uplift"].to_numpy(dtype=float),
        budget=budget,
        intervention_cost=intervention_cost,
        customer_ltv=customer_ltv,
        max_customers=max_customers,
    )

    targeted_only = rec_df[rec_df["is_targeted"]]
    top_targets = [
        {
            "priority_rank": int(r["priority_rank"]),
            "customer_index": int(r["customer_index"]),
            "split": str(r["split"]),
            "segment": str(r["segment"]),
            "churn_probability": round(float(r["churn_probability"]), 5),
            "retention_uplift": round(float(r["retention_uplift"]), 5),
            "expected_retention_benefit": round(float(r["expected_retention_benefit"]), 2),
            "net_expected_value": round(float(r["net_expected_value"]), 2),
            "recommended_action": str(r["recommended_action"]),
            "is_targeted": bool(r["is_targeted"]),
        }
        for _, r in rec_df.head(limit).iterrows()
    ]

    return {
        "total_evaluated": int(len(rec_df)),
        "total_targeted": int(len(targeted_only)),
        "policy_comparison": policy_cmp,
        "top_recommendations": top_targets,
    }
