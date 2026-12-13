"""Dataset ingestion, schema validation, and Exploratory Data Analysis (EDA) endpoints."""

import numpy as np
from fastapi import APIRouter, HTTPException

from app.ml.data_loader import load_and_prepare_dataset
from app.services.ml_store import ArtifactNotReadyError, get_ml_store

router = APIRouter(prefix="/dataset", tags=["dataset"])


@router.get("/summary")
def get_dataset_summary():
    store = get_ml_store()
    try:
        summary = store.get_summary()
        return {
            "validation_report": summary["validation_report"],
            "dataset_info": {
                "name": "Orange Belgium Customer Churn Uplift Dataset",
                "citation": "Verhelst et al. (2023/2025), arXiv:2312.07206",
                "license": "CC BY-NC-ND 4.0",
                "intervention_definition": "Binary outbound retention call assignment (t in {0, 1})",
                "outcome_definition": "2-month post-campaign customer churn (y in {0, 1})",
            },
        }
    except ArtifactNotReadyError:
        _, report = load_and_prepare_dataset()
        return {"validation_report": report.to_dict()}


@router.post("/validate")
def validate_dataset(force_reload: bool = False):
    try:
        df, report = load_and_prepare_dataset(force_reload=force_reload)
        get_ml_store().invalidate()
        return {
            "status": "validated",
            "split_counts": df["split"].value_counts().to_dict(),
            "validation_report": report.to_dict(),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Dataset validation failed: {exc}") from exc


@router.get("/eda")
def get_eda_statistics():
    store = get_ml_store()
    df = store.get_dataset()
    pc_cols, factor_cols = store.get_active_columns()

    # Variance explained proxy across top 15 PCs
    pc_vars = [
        {"feature": c, "std": round(float(df[c].std()), 4), "mean": round(float(df[c].mean()), 4), "min": round(float(df[c].min()), 3), "max": round(float(df[c].max()), 3)}
        for c in pc_cols[:15]
    ]

    # Churn & treatment rate by top FACTOR columns
    factor_breakdowns = {}
    for fc in factor_cols[:6]:
        grp = (
            df.groupby(fc, observed=False)
            .agg(count=("y", "count"), churn_rate=("y", "mean"), treatment_rate=("t", "mean"))
            .reset_index()
            .sort_values("count", ascending=False)
            .head(8)
        )
        factor_breakdowns[fc] = [
            {
                "level": str(row[fc]),
                "count": int(row["count"]),
                "churn_rate": round(float(row["churn_rate"]), 5),
                "treatment_rate": round(float(row["treatment_rate"]), 5),
            }
            for _, row in grp.iterrows()
        ]

    # Split consistency check
    split_stats = []
    for sp in ["train", "val", "test"]:
        sub = df[df["split"] == sp]
        split_stats.append({
            "split": sp,
            "count": int(len(sub)),
            "treatment_rate": round(float(sub["t"].mean()), 5),
            "churn_rate": round(float(sub["y"].mean()), 5),
        })

    # PC1 histogram
    pc1_vals = np.clip(df["PC1"].to_numpy(dtype=float), -10, 20)
    hist_counts, hist_edges = np.histogram(pc1_vals, bins=20)
    pc1_hist = [
        {"bin": f"{hist_edges[i]:.1f} to {hist_edges[i+1]:.1f}", "count": int(hist_counts[i])}
        for i in range(len(hist_counts))
    ]

    return {
        "split_stats": split_stats,
        "top_pc_stats": pc_vars,
        "factor_breakdowns": factor_breakdowns,
        "pc1_histogram": pc1_hist,
    }
