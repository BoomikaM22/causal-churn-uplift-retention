"""Conventional churn prediction models: Logistic Regression, Random Forest, XGBoost, LightGBM."""

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from app.core.logging import get_logger
from app.ml.data_loader import OUTCOME_COL, TREATMENT_COL, get_active_feature_columns
from app.ml.metrics import evaluate_churn_predictions
from app.ml.preprocessing import build_preprocessor

logger = get_logger(__name__)


def get_churn_model_specs(random_state: int = 42) -> dict[str, dict[str, Any]]:
    """Return model constructors and hyperparameter metadata for all 4 churn classifiers."""
    return {
        "logistic_regression": {
            "display_name": "Logistic Regression",
            "estimator": LogisticRegression(C=0.1, max_iter=1000, solver="lbfgs", random_state=random_state),
            "hyperparameters": {"C": 0.1, "max_iter": 1000, "solver": "lbfgs", "penalty": "l2"},
        },
        "random_forest": {
            "display_name": "Random Forest Classifier",
            "estimator": RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_leaf=10,
                max_features="sqrt",
                n_jobs=-1,
                random_state=random_state,
            ),
            "hyperparameters": {
                "n_estimators": 200,
                "max_depth": 10,
                "min_samples_leaf": 10,
                "max_features": "sqrt",
            },
        },
        "xgboost": {
            "display_name": "XGBoost Classifier",
            "estimator": XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=2.0,
                eval_metric="logloss",
                n_jobs=-1,
                random_state=random_state,
            ),
            "hyperparameters": {
                "n_estimators": 200,
                "max_depth": 4,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_lambda": 2.0,
            },
        },
        "lightgbm": {
            "display_name": "LightGBM Classifier",
            "estimator": LGBMClassifier(
                n_estimators=200,
                max_depth=5,
                num_leaves=24,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=2.0,
                min_child_samples=25,
                n_jobs=-1,
                verbose=-1,
                random_state=random_state,
            ),
            "hyperparameters": {
                "n_estimators": 200,
                "max_depth": 5,
                "num_leaves": 24,
                "learning_rate": 0.05,
                "min_child_samples": 25,
            },
        },
    }


def train_and_evaluate_churn_models(
    df: pd.DataFrame,
    models_dir: str | Path,
    constant_columns: list[str] | None = None,
    cv_folds: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Train all 4 conventional churn classifiers using 5-fold stratified OOF CV on the dev pool
    (train + val), then fit on dev and evaluate on the untouched holdout test set.
    """
    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)

    pc_cols, factor_cols = get_active_feature_columns(constant_columns)
    feature_cols = pc_cols + factor_cols

    dev_mask = df["split"].isin(["train", "val"]).to_numpy()
    test_mask = (df["split"] == "test").to_numpy()

    X_dev = df.loc[dev_mask, feature_cols].reset_index(drop=True)
    y_dev = df.loc[dev_mask, OUTCOME_COL].to_numpy(dtype=int)
    t_dev = df.loc[dev_mask, TREATMENT_COL].to_numpy(dtype=int)

    X_test = df.loc[test_mask, feature_cols].reset_index(drop=True)
    y_test = df.loc[test_mask, OUTCOME_COL].to_numpy(dtype=int)

    # Joint (t, y) stratification for OOF folds
    dev_strata = t_dev * 2 + y_dev
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    specs = get_churn_model_specs(random_state=random_state)
    results: dict[str, Any] = {}
    all_customer_probs: dict[str, np.ndarray] = {}

    X_all = df[feature_cols].reset_index(drop=True)

    for model_key, spec in specs.items():
        t0 = time.perf_counter()
        logger.info("Training churn model", extra={"extra_fields": {"model": model_key}})

        oof_probs = np.zeros(len(X_dev), dtype=np.float64)
        for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_dev, dev_strata)):
            fold_pipe = Pipeline([
                ("prep", build_preprocessor(pc_cols, factor_cols, encode_mode="onehot", scale_numeric=True)),
                ("clf", clone(spec["estimator"])),
            ])
            fold_pipe.fit(X_dev.iloc[tr_idx], y_dev[tr_idx])
            oof_probs[va_idx] = fold_pipe.predict_proba(X_dev.iloc[va_idx])[:, 1]

        oof_metrics = evaluate_churn_predictions(y_dev, oof_probs)
        chosen_threshold = oof_metrics["threshold"]

        # Fit final model on full dev pool (train+val) and evaluate on untouched test set
        final_pipe = Pipeline([
            ("prep", build_preprocessor(pc_cols, factor_cols, encode_mode="onehot", scale_numeric=True)),
            ("clf", clone(spec["estimator"])),
        ])
        final_pipe.fit(X_dev, y_dev)
        test_probs = final_pipe.predict_proba(X_test)[:, 1]
        test_metrics = evaluate_churn_predictions(y_test, test_probs, threshold=chosen_threshold)

        # Store non-leaking scores: OOF probabilities for dev rows, held-out test probabilities for test rows
        full_probs = np.zeros(len(df), dtype=np.float64)
        full_probs[dev_mask] = oof_probs
        full_probs[test_mask] = test_probs
        all_customer_probs[model_key] = full_probs

        elapsed = time.perf_counter() - t0
        artifact_file = models_path / f"churn_{model_key}.joblib"
        joblib.dump(
            {
                "model_key": model_key,
                "display_name": spec["display_name"],
                "pipeline": final_pipe,
                "pc_cols": pc_cols,
                "factor_cols": factor_cols,
                "threshold": chosen_threshold,
                "hyperparameters": spec["hyperparameters"],
            },
            artifact_file,
        )

        results[model_key] = {
            "model_name": model_key,
            "display_name": spec["display_name"],
            "model_family": "churn",
            "version": "1.0.0",
            "hyperparameters": spec["hyperparameters"],
            "artifact_path": str(artifact_file),
            "training_time_sec": round(elapsed, 3),
            "train_samples": int(len(X_dev)),
            "test_samples": int(len(X_test)),
            "cv_oof": oof_metrics,
            "test": test_metrics,
        }
        logger.info(
            "Completed churn model",
            extra={
                "extra_fields": {
                    "model": model_key,
                    "oof_roc_auc": round(oof_metrics["roc_auc"], 4),
                    "test_roc_auc": round(test_metrics["roc_auc"], 4),
                }
            },
        )

    # Select best churn model by OOF ROC-AUC (model selection strictly on OOF, never test)
    best_model_key = max(results.keys(), key=lambda k: results[k]["cv_oof"]["roc_auc"])
    return {
        "best_model": best_model_key,
        "models": results,
        "customer_probabilities": all_customer_probs,
    }
