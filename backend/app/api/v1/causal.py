"""Causal inference, ATE/CATE distributions, propensity balance, and research experiments endpoints."""

from fastapi import APIRouter, HTTPException
import numpy as np

from app.services.ml_store import ArtifactNotReadyError, get_ml_store

router = APIRouter(prefix="/causal", tags=["causal"])


@router.get("/overview")
def get_causal_overview():
    store = get_ml_store()
    try:
        summary = store.get_summary()
        insights = store.get_insights()
    except ArtifactNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    # CATE histogram across population (retention uplift u(x) = -tau(x))
    u_vals = insights["retention_uplift"].to_numpy(dtype=float)
    q_low, q_high = np.quantile(u_vals, [0.01, 0.99])
    counts, edges = np.histogram(np.clip(u_vals, q_low, q_high), bins=24)
    cate_histogram = [
        {
            "bin_start": round(float(edges[i]), 5),
            "bin_end": round(float(edges[i + 1]), 5),
            "label": f"{edges[i]*100:+.2f}%",
            "count": int(counts[i]),
        }
        for i in range(len(counts))
    ]

    # Treatment vs control observed churn rates overall and by decile of estimated uplift
    insights_sorted = insights.sort_values("retention_uplift", ascending=False).reset_index(drop=True)
    insights_sorted["decile"] = np.floor(np.arange(len(insights_sorted)) / len(insights_sorted) * 10).astype(int) + 1
    decile_outcomes = []
    for dec in range(1, 11):
        sub = insights_sorted[insights_sorted["decile"] == dec]
        ctrl = sub[sub["t"] == 0]
        trt = sub[sub["t"] == 1]
        c_churn = float(ctrl["y"].mean()) if len(ctrl) > 0 else 0.0
        t_churn = float(trt["y"].mean()) if len(trt) > 0 else 0.0
        decile_outcomes.append({
            "decile": f"D{dec}",
            "avg_estimated_uplift": round(float(sub["retention_uplift"].mean()), 5),
            "control_churn_rate": round(c_churn, 5),
            "treated_churn_rate": round(t_churn, 5),
            "observed_retention_gain": round(c_churn - t_churn, 5),
            "n_control": int(len(ctrl)),
            "n_treated": int(len(trt)),
        })

    # Sample of CATE with 95% confidence intervals (top/mid/bottom stratified sample of 60 customers)
    sample_idx = np.linspace(0, len(insights_sorted) - 1, 60, dtype=int)
    ci_sample = [
        {
            "customer_index": int(insights_sorted.iloc[i]["customer_index"]),
            "retention_uplift": round(float(insights_sorted.iloc[i]["retention_uplift"]), 5),
            "ci_lower": round(float(insights_sorted.iloc[i]["ci_lower"]), 5),
            "ci_upper": round(float(insights_sorted.iloc[i]["ci_upper"]), 5),
            "segment": str(insights_sorted.iloc[i]["segment"]),
        }
        for i in sample_idx
    ]

    return {
        "causal_forest_details": summary["causal_forest_details"],
        "propensity_diagnostics": summary["propensity_diagnostics"],
        "cate_summary_stats": {
            "mean": round(float(np.mean(u_vals)), 6),
            "std": round(float(np.std(u_vals)), 6),
            "min": round(float(np.min(u_vals)), 6),
            "p10": round(float(np.quantile(u_vals, 0.10)), 6),
            "p50": round(float(np.median(u_vals)), 6),
            "p90": round(float(np.quantile(u_vals, 0.90)), 6),
            "max": round(float(np.max(u_vals)), 6),
            "positive_fraction": round(float(np.mean(u_vals > 0)), 4),
        },
        "cate_histogram": cate_histogram,
        "decile_outcomes": decile_outcomes,
        "confidence_interval_sample": ci_sample,
        "research_experiments": summary["research_experiments"],
    }
