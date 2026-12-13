"""Business Simulator endpoints: interactive budget, cost, LTV, and strategy comparison."""

from fastapi import APIRouter, HTTPException
import numpy as np

from app.ml.optimizer import compare_targeting_policies
from app.schemas.api import BusinessSimulationRequest
from app.services.ml_store import ArtifactNotReadyError, get_ml_store

router = APIRouter(prefix="/simulator", tags=["simulator"])


@router.post("/run")
def run_business_simulation(req: BusinessSimulationRequest):
    store = get_ml_store()
    try:
        df = store.get_insights().copy()
    except ArtifactNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if req.split_filter in {"train", "val", "test"}:
        df = df[df["split"] == req.split_filter].reset_index(drop=True)

    y = df["y"].to_numpy(dtype=int)
    t = df["t"].to_numpy(dtype=int)
    prop = df["propensity_score"].to_numpy(dtype=float)
    mu0 = df["p_churn_control"].to_numpy(dtype=float)
    mu1 = df["p_churn_treatment"].to_numpy(dtype=float)
    churn_p = df["churn_probability"].to_numpy(dtype=float)
    uplift = df["retention_uplift"].to_numpy(dtype=float)

    current_cmp = compare_targeting_policies(
        y_churn=y,
        t=t,
        propensity=prop,
        mu0_churn=mu0,
        mu1_churn=mu1,
        churn_prob=churn_p,
        retention_uplift=uplift,
        budget=req.budget,
        intervention_cost=req.intervention_cost,
        customer_ltv=req.customer_ltv,
        max_customers=req.max_customers,
    )

    # Sweep across budget fractions 10% -> 100% of population cost for strategy curve
    n = len(df)
    max_possible_budget = n * req.intervention_cost
    sweep_curve = []
    for pct in [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 1.0]:
        b_val = pct * max_possible_budget
        sweep = compare_targeting_policies(
            y_churn=y,
            t=t,
            propensity=prop,
            mu0_churn=mu0,
            mu1_churn=mu1,
            churn_prob=churn_p,
            retention_uplift=uplift,
            budget=b_val,
            intervention_cost=req.intervention_cost,
            customer_ltv=req.customer_ltv,
        )
        pol = sweep["policies"]
        sweep_curve.append({
            "target_pct": round(pct * 100, 0),
            "budget": round(b_val, 0),
            "causal_net_value": round(pol["causal_uplift"]["simulated_net_business_value"], 2),
            "churn_net_value": round(pol["churn_risk"]["simulated_net_business_value"], 2),
            "random_net_value": round(pol["random"]["simulated_net_business_value"], 2),
            "causal_inc_retained": round(pol["causal_uplift"]["simulated_incremental_retained"], 2),
            "churn_inc_retained": round(pol["churn_risk"]["simulated_incremental_retained"], 2),
            "causal_dr_gain_pp": round(pol["causal_uplift"]["dr_gain_over_treat_none"] * 100, 4),
            "churn_dr_gain_pp": round(pol["churn_risk"]["dr_gain_over_treat_none"] * 100, 4),
        })

    return {
        "offer_name": req.offer_name,
        "split_filter": req.split_filter,
        "simulation_disclaimer": current_cmp["simulation_disclaimer"],
        "scenario": current_cmp,
        "budget_sweep_curve": sweep_curve,
    }
