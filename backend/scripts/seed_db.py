"""Seed PostgreSQL database from pre-trained Parquet and JSON pipeline artifacts."""

import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.core.database import SessionLocal, init_db
from app.core.logging import configure_logging, get_logger
from app.ml.data_loader import load_and_prepare_dataset
from app.ml.optimizer import build_customer_recommendations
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


def seed_database() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    processed_dir = Path(settings.processed_dir)
    summary_path = processed_dir / "experiment_summary.json"
    insights_path = processed_dir / "customer_insights.parquet"
    if not summary_path.exists() or not insights_path.exists():
        raise FileNotFoundError("Pipeline artifacts missing. Run train_pipeline.py first.")

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    insights = pd.read_parquet(insights_path)
    df_raw, _ = load_and_prepare_dataset()
    val_report = summary["validation_report"]

    rec_df = build_customer_recommendations(
        insights, budget=15000.0, intervention_cost=15.0, customer_ltv=350.0
    )

    init_db()
    db = SessionLocal()
    try:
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
            source_file=settings.raw_dataset_path,
            row_count=val_report["row_count"],
            feature_count=val_report["feature_count"],
            treatment_rate=val_report["treatment_rate"],
            churn_rate=val_report["churn_rate"],
            control_churn_rate=val_report["control_churn_rate"],
            treated_churn_rate=val_report["treated_churn_rate"],
            constant_columns=val_report["constant_columns"],
            validation_report=val_report,
        )
        db.add(ds_meta)
        db.flush()

        pc_all = [f"PC{i}" for i in range(1, 161)]
        fac_all = [f"FACTOR{i}" for i in range(1, 19)]
        customer_objs = []
        for row in df_raw.itertuples(index=False):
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
        db.bulk_save_objects(customer_objs)
        db.flush()

        cust_rows = db.query(Customer.id, Customer.customer_index).all()
        idx_to_id = {c_idx: c_id for c_id, c_idx in cust_rows}

        best_churn = summary["best_churn_model"]
        best_churn_mv_id = None
        for mkey, minfo in summary["churn_models"].items():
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
        for mkey, minfo in summary["uplift_models"].items():
            mv = ModelVersion(
                model_name=minfo["model_name"],
                model_family=minfo["model_family"],
                version=minfo["version"],
                is_active=(mkey == "causal_forest_dml" or mkey == summary["best_uplift_model"]),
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

        best_thresh = summary["churn_models"][best_churn]["cv_oof"]["threshold"]
        pred_objs = []
        te_objs = []
        for r in insights.itertuples(index=False):
            cid = idx_to_id[int(r.customer_index)]
            p = float(r.churn_probability)
            tier = "High" if p >= max(best_thresh, 0.08) else ("Medium" if p >= 0.035 else "Low")
            pred_objs.append(
                PredictionResult(
                    customer_id=cid,
                    model_version_id=best_churn_mv_id,
                    churn_probability=p,
                    risk_tier=tier,
                    predicted_label=int(p >= best_thresh),
                    model_scores={
                        "logistic_regression": round(float(r.prob_logistic_regression), 6),
                        "random_forest": round(float(r.prob_random_forest), 6),
                        "xgboost": round(float(r.prob_xgboost), 6),
                        "lightgbm": round(float(r.prob_lightgbm), 6),
                    },
                )
            )
            te_objs.append(
                TreatmentEffectEstimate(
                    customer_id=cid,
                    model_version_id=cf_mv_id,
                    propensity_score=float(r.propensity_score),
                    p_churn_control=float(r.p_churn_control),
                    p_churn_treatment=float(r.p_churn_treatment),
                    ite_churn=float(r.ite_churn),
                    retention_uplift=float(r.retention_uplift),
                    ci_lower=float(r.ci_lower),
                    ci_upper=float(r.ci_upper),
                    std_error=float(r.std_error),
                    segment=str(r.segment),
                )
            )
        db.bulk_save_objects(pred_objs)
        db.bulk_save_objects(te_objs)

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

        rec_objs = [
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
            for row in rec_df.itertuples(index=False)
        ]
        db.bulk_save_objects(rec_objs)
        db.commit()
        logger.info("Seeded PostgreSQL successfully", extra={"extra_fields": {"customers": len(customer_objs)}})
    finally:
        db.close()


if __name__ == "__main__":
    seed_database()
