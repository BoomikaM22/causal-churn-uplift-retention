"""Advanced research experiments: sensitivity analysis, ablation studies, and model stability."""

from typing import Any
import numpy as np
import pandas as pd

from app.core.logging import get_logger
from app.ml.data_loader import OUTCOME_COL, TREATMENT_COL, get_active_feature_columns
from app.ml.metrics import compute_dr_policy_value, compute_uplift_and_qini
from app.ml.preprocessing import build_preprocessor
from app.ml.uplift_models import TLearnerUplift, build_causal_forest_dml

logger = get_logger(__name__)


def run_sensitivity_analysis(
    y_test: np.ndarray,
    t_test: np.ndarray,
    prop_test: np.ndarray,
    mu0_test: np.ndarray,
    mu1_test: np.ndarray,
    cf_uplift_test: np.ndarray,
    cf_se_test: np.ndarray,
) -> dict[str, Any]:
    """
    Evaluate sensitivity of causal policy evaluation and segmentation to:
    1. Propensity clipping thresholds (positivity trimming).
    2. Uplift decision thresholds (Persuadables cutoff).
    """
    clip_results = []
    for clip_val in [0.01, 0.05, 0.10, 0.15]:
        prop_c = np.clip(prop_test, clip_val, 1.0 - clip_val)
        dr = compute_dr_policy_value(
            y_test, t_test, prop_c, mu0_test, mu1_test, (cf_uplift_test > 0).astype(int)
        )
        clip_results.append({
            "clip_threshold": clip_val,
            "dr_policy_value": round(dr["dr_policy_value"], 6),
            "dr_gain_over_none": round(dr["dr_gain_over_none"], 6),
            "target_rate": round(dr["target_rate"], 4),
        })

    threshold_results = []
    for delta in [0.0, 0.0025, 0.005, 0.010, 0.015]:
        pi = (cf_uplift_test >= delta).astype(int)
        dr = compute_dr_policy_value(
            y_test, t_test, np.clip(prop_test, 0.05, 0.95), mu0_test, mu1_test, pi
        )
        # Share of targeted customers with statistically positive z > 1.0
        high_conf_share = float(np.mean((cf_uplift_test / np.maximum(cf_se_test, 1e-4)) > 1.0)) if pi.sum() > 0 else 0.0
        threshold_results.append({
            "uplift_threshold": delta,
            "targeted_fraction": round(float(np.mean(pi)), 4),
            "dr_policy_value": round(dr["dr_policy_value"], 6),
            "dr_gain_over_none": round(dr["dr_gain_over_none"], 6),
            "high_confidence_share": round(high_conf_share, 4),
        })

    return {
        "propensity_clip_sensitivity": clip_results,
        "uplift_threshold_sensitivity": threshold_results,
    }


def run_ablation_experiments(
    df: pd.DataFrame,
    constant_columns: list[str] | None = None,
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """
    Ablation experiment comparing feature subsets on CausalForestDML (untouched test set):
    1. Full active features (PC1..PC159 + FACTOR1..18 excl. FACTOR3)
    2. Continuous PCA components only (PC1..PC159)
    3. Categorical FACTOR features only (FACTOR1..18 excl. FACTOR3)
    """
    pc_cols, factor_cols = get_active_feature_columns(constant_columns)
    dev_mask = df["split"].isin(["train", "val"]).to_numpy()
    test_mask = (df["split"] == "test").to_numpy()

    y_dev = df.loc[dev_mask, OUTCOME_COL].to_numpy(dtype=int)
    t_dev = df.loc[dev_mask, TREATMENT_COL].to_numpy(dtype=int)
    y_test = df.loc[test_mask, OUTCOME_COL].to_numpy(dtype=int)
    t_test = df.loc[test_mask, TREATMENT_COL].to_numpy(dtype=int)

    configs = [
        ("Full Active Features (PC + Factor)", pc_cols, factor_cols),
        ("PCA Components Only (PC1-PC159)", pc_cols, []),
        ("Categorical Factors Only", [], factor_cols),
    ]

    ablation_rows = []
    for label, use_pc, use_fac in configs:
        cols = use_pc + use_fac
        prep = build_preprocessor(use_pc, use_fac, encode_mode="onehot", scale_numeric=True)
        X_dev = np.asarray(prep.fit_transform(df.loc[dev_mask, cols]), dtype=np.float64)
        X_test = np.asarray(prep.transform(df.loc[test_mask, cols]), dtype=np.float64)

        cf = build_causal_forest_dml(cv_folds=3, random_state=random_state)
        cf.fit(Y=y_dev, T=t_dev, X=X_dev)
        u_test = -cf.effect(X_test).ravel()
        q = compute_uplift_and_qini(y_test, t_test, u_test)
        ablation_rows.append({
            "variant": label,
            "num_input_features": len(cols),
            "test_qini_coefficient": round(q["qini_coefficient"], 6),
            "test_auuc": round(q["auuc"], 4),
            "test_uplift_at_20": round(q["uplift_at_20"], 5),
            "test_ate_uplift": round(float(np.mean(u_test)), 5),
        })
    return ablation_rows


def run_stability_analysis(
    df: pd.DataFrame,
    constant_columns: list[str] | None = None,
    seeds: tuple[int, ...] = (42, 101, 202),
) -> dict[str, Any]:
    """Evaluate CausalForestDML stability across multiple random seeds on the untouched test set."""
    pc_cols, factor_cols = get_active_feature_columns(constant_columns)
    cols = pc_cols + factor_cols

    dev_mask = df["split"].isin(["train", "val"]).to_numpy()
    test_mask = (df["split"] == "test").to_numpy()

    prep = build_preprocessor(pc_cols, factor_cols, encode_mode="onehot", scale_numeric=True)
    X_dev = np.asarray(prep.fit_transform(df.loc[dev_mask, cols]), dtype=np.float64)
    X_test = np.asarray(prep.transform(df.loc[test_mask, cols]), dtype=np.float64)
    y_dev = df.loc[dev_mask, OUTCOME_COL].to_numpy(dtype=int)
    t_dev = df.loc[dev_mask, TREATMENT_COL].to_numpy(dtype=int)
    y_test = df.loc[test_mask, OUTCOME_COL].to_numpy(dtype=int)
    t_test = df.loc[test_mask, TREATMENT_COL].to_numpy(dtype=int)

    seed_runs = []
    top20_sets: list[set[int]] = []
    qinis = []
    ates = []

    for seed in seeds:
        cf = build_causal_forest_dml(cv_folds=3, random_state=seed)
        cf.fit(Y=y_dev, T=t_dev, X=X_dev)
        u_test = -cf.effect(X_test).ravel()
        q = compute_uplift_and_qini(y_test, t_test, u_test)
        ate = float(np.mean(u_test))
        qinis.append(q["qini_coefficient"])
        ates.append(ate)
        top_k = set(np.argsort(-u_test)[: max(1, int(0.2 * len(u_test)))].tolist())
        top20_sets.append(top_k)
        seed_runs.append({
            "seed": seed,
            "ate_uplift": round(ate, 6),
            "qini_coefficient": round(q["qini_coefficient"], 6),
            "auuc": round(q["auuc"], 4),
            "uplift_at_20": round(q["uplift_at_20"], 5),
        })

    # Pairwise Jaccard overlap of top-20% targeted customers across seeds
    jaccards = []
    for i in range(len(top20_sets)):
        for j in range(i + 1, len(top20_sets)):
            inter = len(top20_sets[i] & top20_sets[j])
            union = len(top20_sets[i] | top20_sets[j])
            jaccards.append(inter / max(union, 1))

    return {
        "seed_runs": seed_runs,
        "ate_mean": round(float(np.mean(ates)), 6),
        "ate_std": round(float(np.std(ates)), 6),
        "qini_mean": round(float(np.mean(qinis)), 6),
        "qini_std": round(float(np.std(qinis)), 6),
        "top20_jaccard_overlap_mean": round(float(np.mean(jaccards)) if jaccards else 1.0, 4),
    }
