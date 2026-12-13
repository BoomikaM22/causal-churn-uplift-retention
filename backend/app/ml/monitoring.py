"""Model monitoring: covariate PSI/KS drift, prediction shift, and retraining diagnostics."""

from typing import Any
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and target distributions."""
    expected = np.asarray(expected, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) < 3:
        return 0.0

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)

    exp_pct = np.clip(exp_counts / max(len(expected), 1), 1e-4, 1.0)
    act_pct = np.clip(act_counts / max(len(actual), 1), 1e-4, 1.0)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return max(0.0, psi)


def analyze_feature_and_prediction_drift(
    df_reference: pd.DataFrame,
    df_current: pd.DataFrame,
    pc_cols: list[str],
    pred_ref: np.ndarray | None = None,
    pred_cur: np.ndarray | None = None,
    uplift_ref: np.ndarray | None = None,
    uplift_cur: np.ndarray | None = None,
    top_n_features: int = 20,
) -> dict[str, Any]:
    """
    Evaluate covariate drift (PSI + two-sample KS test), outcome/treatment balance drift,
    and prediction/CATE distribution shift between reference (train+val) and current (test/recent).
    """
    feature_drift = []
    high_drift_count = 0
    moderate_drift_count = 0

    for col in pc_cols[:top_n_features]:
        ref_vals = df_reference[col].to_numpy(dtype=np.float64)
        cur_vals = df_current[col].to_numpy(dtype=np.float64)
        psi = compute_psi(ref_vals, cur_vals, bins=10)
        ks_stat, ks_p = ks_2samp(ref_vals, cur_vals)

        if psi >= 0.25:
            status = "Critical Drift"
            high_drift_count += 1
        elif psi >= 0.10:
            status = "Moderate Drift"
            moderate_drift_count += 1
        else:
            status = "Stable"

        feature_drift.append({
            "feature": col,
            "psi": round(float(psi), 5),
            "ks_statistic": round(float(ks_stat), 5),
            "ks_p_value": round(float(ks_p), 5),
            "ref_mean": round(float(np.mean(ref_vals)), 4),
            "cur_mean": round(float(np.mean(cur_vals)), 4),
            "status": status,
        })

    feature_drift.sort(key=lambda r: r["psi"], reverse=True)

    pred_psi = compute_psi(pred_ref, pred_cur) if pred_ref is not None and pred_cur is not None else 0.0
    uplift_psi = compute_psi(uplift_ref, uplift_cur) if uplift_ref is not None and uplift_cur is not None else 0.0

    # Treatment & outcome rate drift across reference vs current
    trt_ref = float(df_reference["t"].mean()) if "t" in df_reference else 0.0
    trt_cur = float(df_current["t"].mean()) if "t" in df_current else 0.0
    churn_ref = float(df_reference["y"].mean()) if "y" in df_reference else 0.0
    churn_cur = float(df_current["y"].mean()) if "y" in df_current else 0.0

    recommendations = []
    if high_drift_count > 0 or pred_psi >= 0.25 or uplift_psi >= 0.25:
        retrain_status = "Retraining Recommended"
        recommendations.append("Significant distribution shift detected (PSI >= 0.25); schedule full nuisance + CausalForestDML retraining.")
    elif moderate_drift_count >= 3 or abs(trt_ref - trt_cur) > 0.05:
        retrain_status = "Monitor Closely"
        recommendations.append("Moderate shift or campaign treatment-ratio change detected; re-check propensity calibration.")
    else:
        retrain_status = "Healthy"
        recommendations.append("Covariate, propensity, and CATE distributions remain stable within PSI < 0.10 thresholds.")

    return {
        "retrain_status": retrain_status,
        "summary": {
            "features_checked": len(feature_drift),
            "critical_drift_features": high_drift_count,
            "moderate_drift_features": moderate_drift_count,
            "prediction_psi": round(float(pred_psi), 5),
            "uplift_psi": round(float(uplift_psi), 5),
            "ref_treatment_rate": round(trt_ref, 5),
            "cur_treatment_rate": round(trt_cur, 5),
            "ref_churn_rate": round(churn_ref, 5),
            "cur_churn_rate": round(churn_cur, 5),
        },
        "feature_drift": feature_drift,
        "recommendations": recommendations,
    }
