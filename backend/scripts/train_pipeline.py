"""End-to-end reproducible ML training, evaluation, research experiment, and DB seeding pipeline."""

import json
import sys
from pathlib import Path

# Ensure backend/ is on sys.path when executed as a standalone script
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import joblib
import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.core.database import SessionLocal, init_db
from app.core.logging import configure_logging, get_logger
from app.ml.churn_models import train_and_evaluate_churn_models
from app.ml.data_loader import get_active_feature_columns, load_and_prepare_dataset
from app.ml.explainability import compute_global_churn_shap, fit_cate_surrogate_explainer
from app.ml.monitoring import analyze_feature_and_prediction_drift
from app.ml.optimizer import build_customer_recommendations, compare_targeting_policies
from app.ml.research import (
    run_ablation_experiments,
    run_sensitivity_analysis,
    run_stability_analysis,
)
from app.ml.segmentation import segment_population
from app.ml.uplift_models import train_and_evaluate_uplift_and_causal_models
from app.models.entities import (
    CampaignConfiguration,
    Customer,
    DatasetMetadata,
    EvaluationMetric,
    ModelVersion,
    PredictionResult,
    RetentionRecommendation,
    TreatmentEffectEstimate,
)

logger = get_logger(__name__)


def _persist_to_database(
    df: pd.DataFrame,
    val_report_dict: dict,
    churn_out: dict,
    uplift_out: dict,
    segments: np.ndarray,
    rec_df: pd.DataFrame,
) -> None:
    """Persist dataset metadata, customer records, model versions, metrics, predictions, and recommendations to PostgreSQL."""
    init_db()
    db = SessionLocal()
    try:
        # Clean previous seeded snapshot so re-running train_pipeline is idempotent
        for model_cls in [
            RetentionRecommendation,
            TreatmentEffectEstimate,
            PredictionResult,
            EvaluationMetric,
            CampaignConfiguration,
            ModelVersion,
            Customer,
            DatasetMetadata,
        ]:
            db.query(model_cls).delete()
        db.commit()

        ds_meta = DatasetMetadata(
            name="Orange Belgium Customer Churn Uplift",
            source_file=get_settings().raw_dataset_path,
            row_count=val_report_dict["row_count"],
            feature_count=val_report_dict["feature_count"],
            treatment_rate=val_report_dict["treatment_rate"],
            churn_rate=val_report_dict["churn_rate"],
            control_churn_rate=val_report_dict["control_churn_rate"],
            treated_churn_rate=val_report_dict["treated_churn_rate"],
            constant_columns=val_report_dict["constant_columns"],
            validation_report=val_report_dict,
        )
        db.add(ds_meta)
        db.flush()

        # Bulk insert customers
        pc_all = [f"PC{i}" for i in range(1, 161)]
        fac_all = [f"FACTOR{i}" for i in range(1, 19)]
        customer_objs = []
        for row in df.itertuples(index=False):
            rdict = row._asdict()
            customer_objs.append(
                Customer(
                    customer_index=int(rdict["customer_index"]),
                    split=str(rdict["split"]),
                    t=int(rdict["t"]),
                    y=int(rdict["y"]),
                    pc_features={c: float(rdict[c]) for c in pc_all},
                    factor_features={c: str(rdict[c]) for c in fac_all},
                )
            )
        db.bulk_save_objects(customer_objs, return_defaults=True)
        db.flush()

        # Map customer_index -> customer.id
        cust_rows = db.query(Customer.id, Customer.customer_index).all()
        idx_to_id = {c_idx: c_id for c_id, c_idx in cust_rows}

        # Save ModelVersions & EvaluationMetrics
        best_churn = churn_out["best_model"]
        best_churn_mv_id = None
        for mkey, minfo in churn_out["models"].items():
            mv = ModelVersion(
                model_name=minfo["model_name"],
                model_family="churn",
                version=minfo["version"],
                is_active=(mkey == best_churn),
                hyperparameters=minfo["hyperparameters"],
                artifact_path=minfo["artifact_path"],
                training_time_sec=minfo["training_time_sec"],
                train_samples=minfo["train_samples"],
                test_samples=minfo["test_samples"],
            )
            db.add(mv)
            db.flush()
            if mkey == best_churn:
                best_churn_mv_id = mv.id

            for split_name in ["cv_oof", "test"]:
                m = minfo[split_name]
                db.add(
                    EvaluationMetric(
                        model_version_id=mv.id,
                        split=split_name,
                        accuracy=m["accuracy"],
                        precision=m["precision"],
                        recall=m["recall"],
                        f1_score=m["f1_score"],
                        roc_auc=m["roc_auc"],
                        pr_auc=m["pr_auc"],
                        brier_score=m["brier_score"],
                        ece=m["ece"],
                        confusion_matrix=m["confusion_matrix"],
                        extra_curves={"calibration_curve": m["calibration_curve"], "threshold": m["threshold"]},
                    )
                )

        cf_mv_id = None
        for mkey, minfo in uplift_out["models"].items():
            mv = ModelVersion(
                model_name=minfo["model_name"],
                model_family=minfo["model_family"],
                version=minfo["version"],
                is_active=(mkey == "causal_forest_dml" or mkey == uplift_out["best_uplift_model"]),
                hyperparameters=minfo["hyperparameters"],
                artifact_path=minfo["artifact_path"],
                training_time_sec=minfo["training_time_sec"],
                train_samples=minfo["train_samples"],
                test_samples=minfo["test_samples"],
            )
            db.add(mv)
            db.flush()
            if mkey == "causal_forest_dml":
                cf_mv_id = mv.id

            for split_name in ["cv_oof", "test"]:
                m = minfo[split_name]
                db.add(
                    EvaluationMetric(
                        model_version_id=mv.id,
                        split=split_name,
                        qini_coefficient=m["qini_coefficient"],
                        auuc=m["auuc"],
                        uplift_at_10=m["uplift_at_10"],
                        uplift_at_20=m["uplift_at_20"],
                        uplift_at_30=m["uplift_at_30"],
                        uplift_at_50=m["uplift_at_50"],
                        ate_estimate=m["ate_estimate"],
                        ate_ci_lower=m["ate_ci_lower"],
                        ate_ci_upper=m["ate_ci_upper"],
                        dr_policy_value=m["dr_policy_value"],
                        extra_curves={"qini_curve": m["qini_curve"], "dr_gain_over_none": m["dr_gain_over_none"]},
                    )
                )

        # Save PredictionResults for best churn model
        best_probs = churn_out["customer_probabilities"][best_churn]
        best_thresh = churn_out["models"][best_churn]["cv_oof"]["threshold"]
        pred_objs = []
        c_indices = df["customer_index"].to_numpy(dtype=int)
        all_model_keys = list(churn_out["customer_probabilities"].keys())
        for i, c_idx in enumerate(c_indices):
            p = float(best_probs[i])
            tier = "High" if p >= max(best_thresh, 0.08) else ("Medium" if p >= 0.035 else "Low")
            scores_dict = {k: round(float(churn_out["customer_probabilities"][k][i]), 6) for k in all_model_keys}
            pred_objs.append(
                PredictionResult(
                    customer_id=idx_to_id[int(c_idx)],
                    model_version_id=best_churn_mv_id,
                    churn_probability=p,
                    risk_tier=tier,
                    predicted_label=int(p >= best_thresh),
                    model_scores=scores_dict,
                )
            )
        db.bulk_save_objects(pred_objs)

        # Save TreatmentEffectEstimates for CausalForestDML
        fa = uplift_out["full_arrays"]
        cf_uplift = fa["uplift_scores"]["causal_forest_dml"]
        te_objs = []
        for i, c_idx in enumerate(c_indices):
            u = float(cf_uplift[i])
            te_objs.append(
                TreatmentEffectEstimate(
                    customer_id=idx_to_id[int(c_idx)],
                    model_version_id=cf_mv_id,
                    propensity_score=float(fa["propensity"][i]),
                    p_churn_control=float(fa["mu0_churn"][i]),
                    p_churn_treatment=float(fa["mu1_churn"][i]),
                    ite_churn=float(-u),
                    retention_uplift=u,
                    ci_lower=float(fa["cf_ci_lower"][i]),
                    ci_upper=float(fa["cf_ci_upper"][i]),
                    std_error=float(fa["cf_se"][i]),
                    segment=str(segments[i]),
                )
            )
        db.bulk_save_objects(te_objs)

        # Default campaign configuration + recommendations
        camp = CampaignConfiguration(
            name="Default Retention Call Policy ($15k Budget)",
            budget=15000.0,
            intervention_cost=15.0,
            customer_ltv=350.0,
            target_fraction=float(rec_df["is_targeted"].mean()),
            strategy="causal_uplift",
            notes="Configurable business simulation layered on CausalForestDML retention uplift.",
        )
        db.add(camp)
        db.flush()

        rec_objs = []
        for row in rec_df.itertuples(index=False):
            rec_objs.append(
                RetentionRecommendation(
                    customer_id=idx_to_id[int(row.customer_index)],
                    campaign_id=camp.id,
                    segment=str(row.segment),
                    priority_rank=int(row.priority_rank),
                    expected_incremental_benefit=float(row.expected_retention_benefit),
                    net_expected_value=float(row.net_expected_value),
                    recommended_action=str(row.recommended_action),
                    is_targeted=bool(row.is_targeted),
                )
            )
        db.bulk_save_objects(rec_objs)
        db.commit()
        logger.info("Successfully persisted all pipeline outputs to database")
    finally:
        db.close()


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    logger.info("Starting end-to-end Causal Churn & Uplift training pipeline")

    df, val_report = load_and_prepare_dataset(force_reload=True)
    pc_cols, factor_cols = get_active_feature_columns(val_report.constant_columns)

    churn_out = train_and_evaluate_churn_models(
        df=df,
        models_dir=settings.models_dir,
        constant_columns=val_report.constant_columns,
        cv_folds=settings.cv_folds,
        random_state=settings.random_state,
    )

    uplift_out = train_and_evaluate_uplift_and_causal_models(
        df=df,
        models_dir=settings.models_dir,
        constant_columns=val_report.constant_columns,
        cv_folds=settings.cv_folds,
        random_state=settings.random_state,
    )

    best_churn_key = churn_out["best_model"]
    best_churn_probs = churn_out["customer_probabilities"][best_churn_key]
    fa = uplift_out["full_arrays"]
    cf_uplift = fa["uplift_scores"]["causal_forest_dml"]

    segments, prob_pos, responsiveness = segment_population(
        retention_uplifts=cf_uplift,
        baseline_churn_probs=fa["mu0_churn"],
        std_errors=fa["cf_se"],
    )

    customer_summary_df = pd.DataFrame({
        "customer_index": df["customer_index"].to_numpy(dtype=int),
        "split": df["split"].to_numpy(),
        "t": df["t"].to_numpy(dtype=int),
        "y": df["y"].to_numpy(dtype=int),
        "churn_probability": best_churn_probs,
        "p_churn_control": fa["mu0_churn"],
        "p_churn_treatment": fa["mu1_churn"],
        "propensity_score": fa["propensity"],
        "retention_uplift": cf_uplift,
        "ite_churn": -cf_uplift,
        "ci_lower": fa["cf_ci_lower"],
        "ci_upper": fa["cf_ci_upper"],
        "std_error": fa["cf_se"],
        "prob_positive_uplift": prob_pos,
        "responsiveness_score": responsiveness,
        "segment": segments,
        "s_learner_uplift": fa["uplift_scores"]["s_learner"],
        "t_learner_uplift": fa["uplift_scores"]["t_learner"],
        "x_learner_uplift": fa["uplift_scores"]["x_learner"],
        "uplift_rf_uplift": fa["uplift_scores"]["uplift_random_forest"],
    })
    for mkey, probs in churn_out["customer_probabilities"].items():
        customer_summary_df[f"prob_{mkey}"] = probs

    rec_df = build_customer_recommendations(
        customer_summary_df,
        budget=15000.0,
        intervention_cost=15.0,
        customer_ltv=350.0,
    )
    processed_dir = Path(settings.processed_dir)
    customer_summary_df.to_parquet(processed_dir / "customer_insights.parquet", index=False)

    # Explainability: Global Churn SHAP + CATE Surrogate Explainer
    best_churn_artifact = joblib.load(Path(settings.models_dir) / f"churn_{best_churn_key}.joblib")
    dev_df = df[df["split"].isin(["train", "val"])].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    global_churn_shap = compute_global_churn_shap(
        churn_pipeline=best_churn_artifact["pipeline"],
        X_sample=test_df[pc_cols + factor_cols].iloc[:800],
        pc_cols=pc_cols,
        factor_cols=factor_cols,
        top_k=20,
    )
    cate_surrogate_info = fit_cate_surrogate_explainer(
        X_trans=uplift_out["X_dev_transformed"],
        retention_uplift=cf_uplift[df["split"].isin(["train", "val"]).to_numpy()],
        feature_names=uplift_out["feature_names"],
        random_state=settings.random_state,
    )
    joblib.dump(
        {
            "surrogate_model": cate_surrogate_info["surrogate_model"],
            "surrogate_r2": cate_surrogate_info["surrogate_r2"],
            "feature_names": cate_surrogate_info["feature_names"],
        },
        Path(settings.models_dir) / "cate_surrogate_explainer.joblib",
    )

    # Research Experiments on Untouched Test Set
    test_mask = (df["split"] == "test").to_numpy()
    y_test = df.loc[test_mask, "y"].to_numpy(dtype=int)
    t_test = df.loc[test_mask, "t"].to_numpy(dtype=int)

    policy_cmp = compare_targeting_policies(
        y_churn=y_test,
        t=t_test,
        propensity=fa["propensity"][test_mask],
        mu0_churn=fa["mu0_churn"][test_mask],
        mu1_churn=fa["mu1_churn"][test_mask],
        churn_prob=best_churn_probs[test_mask],
        retention_uplift=cf_uplift[test_mask],
        budget=5000.0,
        intervention_cost=15.0,
        customer_ltv=350.0,
    )

    sensitivity = run_sensitivity_analysis(
        y_test=y_test,
        t_test=t_test,
        prop_test=fa["propensity"][test_mask],
        mu0_test=fa["mu0_churn"][test_mask],
        mu1_test=fa["mu1_churn"][test_mask],
        cf_uplift_test=cf_uplift[test_mask],
        cf_se_test=fa["cf_se"][test_mask],
    )
    ablation = run_ablation_experiments(df, val_report.constant_columns, settings.random_state)
    stability = run_stability_analysis(df, val_report.constant_columns)

    drift_report = analyze_feature_and_prediction_drift(
        df_reference=dev_df,
        df_current=test_df,
        pc_cols=pc_cols,
        pred_ref=best_churn_probs[~test_mask],
        pred_cur=best_churn_probs[test_mask],
        uplift_ref=cf_uplift[~test_mask],
        uplift_cur=cf_uplift[test_mask],
    )

    summary_payload = {
        "validation_report": val_report.to_dict(),
        "best_churn_model": best_churn_key,
        "best_uplift_model": uplift_out["best_uplift_model"],
        "churn_models": {k: v for k, v in churn_out["models"].items()},
        "uplift_models": {k: v for k, v in uplift_out["models"].items()},
        "propensity_diagnostics": uplift_out["propensity_diagnostics"],
        "causal_forest_details": uplift_out["causal_forest_details"],
        "global_churn_shap": global_churn_shap,
        "cate_explainability": {
            "surrogate_r2": cate_surrogate_info["surrogate_r2"],
            "top_cate_drivers": cate_surrogate_info["top_cate_drivers"],
        },
        "test_policy_comparison": policy_cmp,
        "research_experiments": {
            "sensitivity": sensitivity,
            "ablation": ablation,
            "stability": stability,
        },
        "monitoring_baseline": drift_report,
    }
    with open(processed_dir / "experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    if "--skip-db" not in sys.argv:
        _persist_to_database(
            df=df,
            val_report_dict=val_report.to_dict(),
            churn_out=churn_out,
            uplift_out=uplift_out,
            segments=segments,
            rec_df=rec_df,
        )
    else:
        logger.info("Skipping DB persistence (--skip-db); run seed_db.py to populate PostgreSQL.")
    logger.info("Pipeline completed successfully.")


if __name__ == "__main__":
    main()
