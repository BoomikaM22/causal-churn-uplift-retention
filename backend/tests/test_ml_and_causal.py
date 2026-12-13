"""Unit and scientific validity tests for preprocessing, metrics, segmentation, optimization, and causal inference."""

import numpy as np
import pandas as pd

from app.ml.metrics import (
    compute_dr_policy_value,
    compute_uplift_and_qini,
    evaluate_churn_predictions,
)
from app.ml.optimizer import build_customer_recommendations, compare_targeting_policies
from app.ml.preprocessing import prepare_inference_frame
from app.ml.segmentation import classify_customer_segment, segment_population


def test_prepare_inference_frame_handles_missing_and_unseen():
    df = prepare_inference_frame(
        records=[{"PC1": "1.25", "FACTOR1": "UNSEEN_LEVEL", "PC2": None}],
        pc_cols=["PC1", "PC2", "PC3"],
        factor_cols=["FACTOR1", "FACTOR2"],
    )
    assert list(df.columns) == ["PC1", "PC2", "PC3", "FACTOR1", "FACTOR2"]
    assert df.loc[0, "PC1"] == 1.25
    assert np.isnan(df.loc[0, "PC2"])
    assert np.isnan(df.loc[0, "PC3"])
    assert df.loc[0, "FACTOR1"] == "UNSEEN_LEVEL"
    assert pd.isna(df.loc[0, "FACTOR2"])


def test_churn_metrics_and_calibration():
    y_true = np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 0])
    y_prob = np.array([0.02, 0.03, 0.04, 0.05, 0.65, 0.72, 0.10, 0.58, 0.01, 0.02])
    m = evaluate_churn_predictions(y_true, y_prob, threshold=0.3)
    assert m["roc_auc"] > 0.95
    assert m["pr_auc"] > 0.90
    assert m["brier_score"] < 0.10
    assert 0.0 <= m["ece"] <= 1.0
    assert m["confusion_matrix"]["tp"] == 3


def test_qini_and_dr_policy_sign_conventions():
    # Higher uplift score ranks treated retained / control churned higher
    y_churn = np.array([0, 0, 1, 1, 0, 1, 0, 0, 1, 0])
    t = np.array([1, 1, 0, 0, 1, 1, 0, 0, 1, 0])
    uplift_scores = np.array([0.08, 0.07, 0.06, 0.05, 0.01, -0.02, -0.01, 0.0, -0.05, 0.0])
    q = compute_uplift_and_qini(y_churn, t, uplift_scores, n_points=5)
    assert "qini_coefficient" in q
    assert "auuc" in q
    assert "uplift_at_20" in q
    assert len(q["qini_curve"]) >= 2

    prop = np.full(10, 0.5)
    mu0 = np.full(10, 0.4)
    mu1 = np.full(10, 0.3)
    dr = compute_dr_policy_value(y_churn, t, prop, mu0, mu1, (uplift_scores > 0).astype(int))
    assert 0.0 <= dr["dr_policy_value"] <= 1.2


def test_segmentation_requires_treatment_effect_not_only_churn():
    # High churn risk + negligible uplift => Lost Causes (not Persuadables)
    s1 = classify_customer_segment(retention_uplift=0.001, baseline_churn_prob=0.25, std_error=0.01)
    assert s1["segment"] == "Lost Causes"

    # Low churn risk + positive uplift => Persuadables
    s2 = classify_customer_segment(retention_uplift=0.02, baseline_churn_prob=0.02, std_error=0.005)
    assert s2["segment"] == "Persuadables"

    # Negative uplift => Sleeping Dogs
    s3 = classify_customer_segment(retention_uplift=-0.02, baseline_churn_prob=0.10, std_error=0.005)
    assert s3["segment"] == "Sleeping Dogs"

    # Low churn risk + neutral uplift => Sure Things
    s4 = classify_customer_segment(retention_uplift=0.001, baseline_churn_prob=0.01, std_error=0.01)
    assert s4["segment"] == "Sure Things"

    segs, ppos, resp = segment_population(
        np.array([0.02, -0.02, 0.001, 0.001]),
        np.array([0.02, 0.10, 0.25, 0.01]),
        np.array([0.005, 0.005, 0.01, 0.01]),
    )
    assert list(segs) == ["Persuadables", "Sleeping Dogs", "Lost Causes", "Sure Things"]
    assert ppos[0] > 0.99
    assert resp[1] < 1.0


def test_retention_optimizer_respects_budget_and_excludes_sleeping_dogs():
    df = pd.DataFrame({
        "customer_index": [1, 2, 3, 4],
        "churn_probability": [0.10, 0.50, 0.05, 0.02],
        "retention_uplift": [0.10, 0.06, -0.03, 0.001],
        "segment": ["Persuadables", "Persuadables", "Sleeping Dogs", "Sure Things"],
    })
    rec = build_customer_recommendations(df, budget=15.0, intervention_cost=15.0, customer_ltv=350.0)
    # Only 1 customer affordable ($15 budget / $15 cost)
    assert int(rec["is_targeted"].sum()) == 1
    assert int(rec.loc[rec["is_targeted"], "customer_index"].iloc[0]) == 1

    cmp_out = compare_targeting_policies(
        y_churn=np.array([0, 1, 0, 0]),
        t=np.array([1, 0, 1, 0]),
        propensity=np.array([0.5, 0.5, 0.5, 0.5]),
        mu0_churn=np.array([0.1, 0.5, 0.05, 0.02]),
        mu1_churn=np.array([0.0, 0.44, 0.08, 0.019]),
        churn_prob=np.array([0.10, 0.50, 0.05, 0.02]),
        retention_uplift=np.array([0.10, 0.06, -0.03, 0.001]),
        budget=15.0,
        intervention_cost=15.0,
        customer_ltv=350.0,
    )
    assert cmp_out["policies"]["causal_uplift"]["targeted_customers"] == 1
    assert "simulation_disclaimer" in cmp_out
