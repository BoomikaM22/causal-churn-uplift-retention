"""Explainable AI module: separate SHAP explanations for churn risk and causal CATE decomposition."""

from typing import Any
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor

from app.core.logging import get_logger
from app.ml.preprocessing import extract_feature_names

logger = get_logger(__name__)


def compute_global_churn_shap(
    churn_pipeline: Any,
    X_sample: pd.DataFrame,
    pc_cols: list[str],
    factor_cols: list[str],
    top_k: int = 20,
) -> dict[str, Any]:
    """Compute global SHAP feature importance for conventional churn prediction."""
    prep = churn_pipeline.named_steps["prep"]
    clf = churn_pipeline.named_steps["clf"]
    feature_names = extract_feature_names(prep, pc_cols, factor_cols)

    X_trans = prep.transform(X_sample)
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()
    X_trans = np.asarray(X_trans, dtype=np.float64)

    cls_name = type(clf).__name__
    if "LogisticRegression" in cls_name:
        explainer = shap.LinearExplainer(clf, X_trans)
        shap_vals = explainer.shap_values(X_trans)
    else:
        explainer = shap.TreeExplainer(clf)
        shap_vals = explainer.shap_values(X_trans)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
            shap_vals = shap_vals[:, :, 1]

    shap_vals = np.asarray(shap_vals, dtype=np.float64)
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    mean_signed = np.mean(shap_vals, axis=0)

    order = np.argsort(-mean_abs)[:top_k]
    features = [
        {
            "feature": feature_names[idx],
            "mean_abs_shap": float(mean_abs[idx]),
            "mean_signed_shap": float(mean_signed[idx]),
            "direction": "Increases Churn Risk" if mean_signed[idx] >= 0 else "Decreases Churn Risk",
        }
        for idx in order
    ]
    return {
        "explanation_scope": "predictive_churn_risk",
        "disclaimer": (
            "SHAP values below explain baseline churn probability P(Y=1|X), NOT causal treatment effects. "
            "High churn risk alone does not prove a retention call will reduce churn."
        ),
        "sample_size": int(len(X_sample)),
        "top_features": features,
    }


def compute_individual_churn_shap(
    churn_pipeline: Any,
    X_row: pd.DataFrame,
    X_background: pd.DataFrame,
    pc_cols: list[str],
    factor_cols: list[str],
    top_k: int = 12,
) -> dict[str, Any]:
    """Compute local SHAP attribution for a single customer's churn risk prediction."""
    prep = churn_pipeline.named_steps["prep"]
    clf = churn_pipeline.named_steps["clf"]
    feature_names = extract_feature_names(prep, pc_cols, factor_cols)

    x_trans = np.asarray(prep.transform(X_row), dtype=np.float64)
    bg_trans = np.asarray(prep.transform(X_background), dtype=np.float64)

    cls_name = type(clf).__name__
    if "LogisticRegression" in cls_name:
        explainer = shap.LinearExplainer(clf, bg_trans)
        sv = explainer.shap_values(x_trans)[0]
        base_val = float(np.atleast_1d(explainer.expected_value)[0])
    else:
        explainer = shap.TreeExplainer(clf)
        sv_raw = explainer.shap_values(x_trans)
        ev = explainer.expected_value
        if isinstance(sv_raw, list):
            sv = sv_raw[1][0]
            base_val = float(np.atleast_1d(ev[1])[0])
        elif isinstance(sv_raw, np.ndarray) and sv_raw.ndim == 3:
            sv = sv_raw[0, :, 1]
            base_val = float(np.atleast_1d(ev)[1] if np.ndim(ev) > 0 and len(np.atleast_1d(ev)) > 1 else np.atleast_1d(ev)[0])
        else:
            sv = sv_raw[0]
            base_val = float(np.atleast_1d(ev)[0])

    sv = np.asarray(sv, dtype=np.float64)
    order = np.argsort(-np.abs(sv))[:top_k]
    contributions = [
        {
            "feature": feature_names[idx],
            "feature_value": float(x_trans[0, idx]),
            "shap_value": float(sv[idx]),
            "impact": "risk_increasing" if sv[idx] >= 0 else "risk_reducing",
        }
        for idx in order
    ]
    return {
        "base_value": base_val,
        "contributions": contributions,
    }


def fit_cate_surrogate_explainer(
    X_trans: np.ndarray,
    retention_uplift: np.ndarray,
    feature_names: list[str],
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Fit an interpretable surrogate tree ensemble to CausalForestDML CATE estimates
    so customer-level treatment-effect drivers can be decomposed via TreeSHAP.
    """
    surrogate = LGBMRegressor(
        n_estimators=120,
        max_depth=4,
        num_leaves=15,
        learning_rate=0.05,
        min_child_samples=30,
        n_jobs=-1,
        verbose=-1,
        random_state=random_state,
    )
    surrogate.fit(X_trans, retention_uplift)
    preds = surrogate.predict(X_trans)
    r2 = float(1.0 - np.sum((retention_uplift - preds) ** 2) / max(np.sum((retention_uplift - np.mean(retention_uplift)) ** 2), 1e-12))

    explainer = shap.TreeExplainer(surrogate)
    sv = np.asarray(explainer.shap_values(X_trans[: min(1500, len(X_trans))]), dtype=np.float64)
    mean_abs = np.mean(np.abs(sv), axis=0)
    mean_signed = np.mean(sv, axis=0)
    order = np.argsort(-mean_abs)[:20]

    top_cate_drivers = [
        {
            "feature": feature_names[idx],
            "mean_abs_cate_shap": float(mean_abs[idx]),
            "mean_signed_cate_shap": float(mean_signed[idx]),
            "direction": "Increases Retention Uplift" if mean_signed[idx] >= 0 else "Reduces Retention Uplift",
        }
        for idx in order
    ]

    return {
        "surrogate_model": surrogate,
        "surrogate_r2": r2,
        "feature_names": feature_names,
        "top_cate_drivers": top_cate_drivers,
    }


def compute_individual_cate_explanation(
    surrogate_model: Any,
    x_trans_row: np.ndarray,
    feature_names: list[str],
    top_k: int = 10,
) -> dict[str, Any]:
    """Explain why an individual customer has positive or negative estimated treatment effect."""
    explainer = shap.TreeExplainer(surrogate_model)
    sv = np.asarray(explainer.shap_values(x_trans_row)[0], dtype=np.float64)
    base_val = float(np.atleast_1d(explainer.expected_value)[0])
    order = np.argsort(-np.abs(sv))[:top_k]

    drivers = [
        {
            "feature": feature_names[idx],
            "feature_value": float(x_trans_row[0, idx]),
            "cate_shap_value": float(sv[idx]),
            "direction": "uplift_increasing" if sv[idx] >= 0 else "uplift_decreasing",
        }
        for idx in order
    ]
    return {
        "baseline_ate_uplift": base_val,
        "drivers": drivers,
        "note": "Decomposes estimated CausalForestDML retention uplift u(x) via surrogate TreeSHAP.",
    }
