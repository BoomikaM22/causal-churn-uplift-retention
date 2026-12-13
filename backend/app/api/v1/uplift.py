"""Uplift curves, Qini curves, AUUC, Uplift@K, and segment uplift comparison endpoints."""

from fastapi import APIRouter, HTTPException
import numpy as np

from app.services.ml_store import ArtifactNotReadyError, get_ml_store

router = APIRouter(prefix="/uplift", tags=["uplift"])


@router.get("/comparison")
def get_uplift_comparison(split: str = "test"):
    store = get_ml_store()
    try:
        summary = store.get_summary()
        insights = store.get_insights()
    except ArtifactNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    metric_split = "cv_oof" if split == "cv_oof" else "test"
    models_out = []
    qini_series = []

    for mkey, minfo in summary["uplift_models"].items():
        m = minfo[metric_split]
        models_out.append({
            "model_name": mkey,
            "display_name": minfo["display_name"],
            "model_family": minfo["model_family"],
            "qini_coefficient": round(float(m["qini_coefficient"]), 6),
            "auuc": round(float(m["auuc"]), 4),
            "uplift_at_10": round(float(m["uplift_at_10"]), 5),
            "uplift_at_20": round(float(m["uplift_at_20"]), 5),
            "uplift_at_30": round(float(m["uplift_at_30"]), 5),
            "uplift_at_50": round(float(m["uplift_at_50"]), 5),
            "ate_estimate": round(float(m["ate_estimate"]), 6),
            "dr_policy_value": round(float(m["dr_policy_value"]), 5),
            "dr_gain_over_none": round(float(m["dr_gain_over_none"]), 6),
        })
        qini_series.append({
            "model_name": mkey,
            "display_name": minfo["display_name"],
            "curve": m["qini_curve"],
        })

    # Merge curves by fraction for Recharts multi-line plotting
    base_curve = qini_series[0]["curve"] if qini_series else []
    merged_curve = []
    for idx, pt in enumerate(base_curve):
        row = {
            "fraction_pct": round(float(pt["fraction"]) * 100, 1),
            "random_baseline": round(float(pt["random_incremental"]), 3),
        }
        for s in qini_series:
            if idx < len(s["curve"]):
                row[s["model_name"]] = round(float(s["curve"][idx]["model_incremental"]), 3)
        merged_curve.append(row)

    # Uplift by segment
    seg_uplift = []
    for seg in ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"]:
        sub = insights[insights["segment"] == seg]
        if len(sub) > 0:
            ctrl = sub[sub["t"] == 0]
            trt = sub[sub["t"] == 1]
            obs_gain = (float(ctrl["y"].mean()) - float(trt["y"].mean())) if (len(ctrl) > 0 and len(trt) > 0) else 0.0
            seg_uplift.append({
                "segment": seg,
                "count": int(len(sub)),
                "estimated_uplift": round(float(sub["retention_uplift"].mean()), 5),
                "observed_retention_gain": round(obs_gain, 5),
                "avg_churn_risk": round(float(sub["churn_probability"].mean()), 5),
            })

    return {
        "split": metric_split,
        "best_uplift_model": summary["best_uplift_model"],
        "models": models_out,
        "qini_chart_data": merged_curve,
        "segment_uplift": seg_uplift,
    }
