"""Uplift Modelling & Causal Inference Engine: S/T/X-Learner, Uplift RF, and CausalForestDML."""

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from econml.dml import CausalForestDML
from econml.grf import CausalForest
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import clone
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from app.core.logging import get_logger
from app.ml.data_loader import OUTCOME_COL, TREATMENT_COL, get_active_feature_columns
from app.ml.metrics import compute_dr_policy_value, compute_uplift_and_qini
from app.ml.preprocessing import build_preprocessor, extract_feature_names

logger = get_logger(__name__)


def compute_covariate_balance(
    X: np.ndarray,
    t: np.ndarray,
    propensity: np.ndarray,
    feature_names: list[str],
    top_k: int = 15,
) -> dict[str, Any]:
    """Compute Standardized Mean Differences (SMD) before and after IPW weighting."""
    e = np.clip(propensity, 0.05, 0.95)
    t1 = t == 1
    t0 = t == 0

    w1 = 1.0 / e[t1]
    w0 = 1.0 / (1.0 - e[t0])

    rows = []
    for j in range(min(len(feature_names), X.shape[1])):
        col = X[:, j]
        m1, m0 = float(np.mean(col[t1])), float(np.mean(col[t0]))
        v1, v0 = float(np.var(col[t1])), float(np.var(col[t0]))
        pooled = np.sqrt(max((v1 + v0) / 2.0, 1e-12))
        smd_unweighted = abs(m1 - m0) / pooled

        wm1 = float(np.average(col[t1], weights=w1))
        wm0 = float(np.average(col[t0], weights=w0))
        smd_ipw = abs(wm1 - wm0) / pooled
        rows.append({
            "feature": feature_names[j],
            "smd_unweighted": round(float(smd_unweighted), 4),
            "smd_ipw": round(float(smd_ipw), 4),
        })

    rows_sorted = sorted(rows, key=lambda r: r["smd_unweighted"], reverse=True)
    return {
        "mean_abs_smd_unweighted": round(float(np.mean([r["smd_unweighted"] for r in rows])), 4),
        "mean_abs_smd_ipw": round(float(np.mean([r["smd_ipw"] for r in rows])), 4),
        "max_smd_unweighted": round(float(np.max([r["smd_unweighted"] for r in rows])), 4),
        "max_smd_ipw": round(float(np.max([r["smd_ipw"] for r in rows])), 4),
        "top_imbalanced_features": rows_sorted[:top_k],
    }


class SLearnerUplift:
    """S-Learner using LightGBM with treatment indicator included as a feature."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.model = LGBMClassifier(
            n_estimators=200,
            max_depth=5,
            num_leaves=24,
            learning_rate=0.05,
            min_child_samples=30,
            reg_lambda=2.0,
            n_jobs=-1,
            verbose=-1,
            random_state=random_state,
        )

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray):
        Xt = np.column_stack([X, t])
        self.model.fit(Xt, y)
        return self

    def predict_mu(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X0 = np.column_stack([X, np.zeros(len(X))])
        X1 = np.column_stack([X, np.ones(len(X))])
        mu0 = self.model.predict_proba(X0)[:, 1]
        mu1 = self.model.predict_proba(X1)[:, 1]
        return mu0, mu1

    def predict_uplift(self, X: np.ndarray) -> np.ndarray:
        mu0, mu1 = self.predict_mu(X)
        return mu0 - mu1


class TLearnerUplift:
    """T-Learner fitting separate outcome models on control (T=0) and treated (T=1)."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        params = dict(
            n_estimators=180,
            max_depth=4,
            num_leaves=18,
            learning_rate=0.05,
            min_child_samples=25,
            reg_lambda=3.0,
            n_jobs=-1,
            verbose=-1,
            random_state=random_state,
        )
        self.mu0_model = LGBMClassifier(**params)
        self.mu1_model = LGBMClassifier(**params)

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray):
        self.mu0_model.fit(X[t == 0], y[t == 0])
        self.mu1_model.fit(X[t == 1], y[t == 1])
        return self

    def predict_mu(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu0 = self.mu0_model.predict_proba(X)[:, 1]
        mu1 = self.mu1_model.predict_proba(X)[:, 1]
        return mu0, mu1

    def predict_uplift(self, X: np.ndarray) -> np.ndarray:
        mu0, mu1 = self.predict_mu(X)
        return mu0 - mu1


class XLearnerUplift:
    """X-Learner (Kunzel et al., 2019) with propensity-weighted imputed treatment effects."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        clf_params = dict(
            n_estimators=180,
            max_depth=4,
            num_leaves=18,
            learning_rate=0.05,
            min_child_samples=25,
            reg_lambda=3.0,
            n_jobs=-1,
            verbose=-1,
            random_state=random_state,
        )
        reg_params = dict(
            n_estimators=150,
            max_depth=4,
            num_leaves=15,
            learning_rate=0.04,
            min_child_samples=30,
            reg_lambda=5.0,
            n_jobs=-1,
            verbose=-1,
            random_state=random_state,
        )
        self.mu0_model = LGBMClassifier(**clf_params)
        self.mu1_model = LGBMClassifier(**clf_params)
        self.tau0_model = LGBMRegressor(**reg_params)
        self.tau1_model = LGBMRegressor(**reg_params)
        self.prop_model = LGBMClassifier(**clf_params)

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray):
        X0, y0 = X[t == 0], y[t == 0]
        X1, y1 = X[t == 1], y[t == 1]

        self.mu0_model.fit(X0, y0)
        self.mu1_model.fit(X1, y1)
        self.prop_model.fit(X, t)

        # Imputed churn-space treatment effects (tau = Y(1) - Y(0))
        d1 = y1 - self.mu0_model.predict_proba(X1)[:, 1]
        d0 = self.mu1_model.predict_proba(X0)[:, 1] - y0

        self.tau1_model.fit(X1, d1)
        self.tau0_model.fit(X0, d0)
        return self

    def predict_mu(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu0 = self.mu0_model.predict_proba(X)[:, 1]
        mu1 = self.mu1_model.predict_proba(X)[:, 1]
        return mu0, mu1

    def predict_uplift(self, X: np.ndarray) -> np.ndarray:
        e = np.clip(self.prop_model.predict_proba(X)[:, 1], 0.05, 0.95)
        tau_churn = e * self.tau0_model.predict(X) + (1.0 - e) * self.tau1_model.predict(X)
        return -tau_churn


class HonestUpliftRandomForest:
    """Honest Uplift Random Forest using Generalized Random Forest (Athey & Wager 2018)."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.forest = CausalForest(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=25,
            honest=True,
            n_jobs=-1,
            random_state=random_state,
        )

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray):
        # GRF CausalForest estimates tau_churn = E[Y(1)-Y(0)|X]
        self.forest.fit(X, t, y)
        return self

    def predict_uplift(self, X: np.ndarray) -> np.ndarray:
        tau_churn = self.forest.predict(X).ravel()
        return -tau_churn


def build_causal_forest_dml(cv_folds: int = 5, random_state: int = 42) -> CausalForestDML:
    """Construct cross-fitted EconML CausalForestDML with regularized LGBM nuisance learners."""
    return CausalForestDML(
        model_y=LGBMRegressor(
            n_estimators=150,
            max_depth=4,
            num_leaves=15,
            learning_rate=0.05,
            min_child_samples=30,
            reg_lambda=3.0,
            n_jobs=-1,
            verbose=-1,
            random_state=random_state,
        ),
        model_t=LGBMClassifier(
            n_estimators=150,
            max_depth=4,
            num_leaves=15,
            learning_rate=0.05,
            min_child_samples=30,
            reg_lambda=3.0,
            n_jobs=-1,
            verbose=-1,
            random_state=random_state,
        ),
        discrete_treatment=True,
        cv=cv_folds,
        n_estimators=240,
        max_depth=10,
        min_samples_leaf=25,
        honest=True,
        mc_iters=None,
        n_jobs=-1,
        random_state=random_state,
    )


def train_and_evaluate_uplift_and_causal_models(
    df: pd.DataFrame,
    models_dir: str | Path,
    constant_columns: list[str] | None = None,
    cv_folds: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Train S-Learner, T-Learner, X-Learner, Uplift Random Forest, and CausalForestDML.
    Uses 5-fold stratified OOF CV on dev pool (train+val) for selection/diagnostics,
    and evaluates final models on the untouched holdout test set.
    """
    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)

    pc_cols, factor_cols = get_active_feature_columns(constant_columns)
    feature_cols = pc_cols + factor_cols

    dev_mask = df["split"].isin(["train", "val"]).to_numpy()
    test_mask = (df["split"] == "test").to_numpy()

    X_dev_raw = df.loc[dev_mask, feature_cols].reset_index(drop=True)
    y_dev = df.loc[dev_mask, OUTCOME_COL].to_numpy(dtype=int)
    t_dev = df.loc[dev_mask, TREATMENT_COL].to_numpy(dtype=int)

    X_test_raw = df.loc[test_mask, feature_cols].reset_index(drop=True)
    y_test = df.loc[test_mask, OUTCOME_COL].to_numpy(dtype=int)
    t_test = df.loc[test_mask, TREATMENT_COL].to_numpy(dtype=int)

    # Fit shared preprocessor strictly on dev pool (or per fold during OOF CV)
    dev_strata = t_dev * 2 + y_dev
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    # 1. Cross-fitted Propensity & Nuisance Outcomes for Doubly Robust Policy Evaluation
    prop_oof = np.zeros(len(X_dev_raw), dtype=np.float64)
    mu0_oof = np.zeros(len(X_dev_raw), dtype=np.float64)
    mu1_oof = np.zeros(len(X_dev_raw), dtype=np.float64)

    for tr_idx, va_idx in skf.split(X_dev_raw, dev_strata):
        prep_fold = build_preprocessor(pc_cols, factor_cols, encode_mode="onehot", scale_numeric=True)
        X_tr = prep_fold.fit_transform(X_dev_raw.iloc[tr_idx])
        X_va = prep_fold.transform(X_dev_raw.iloc[va_idx])

        prop_clf = LGBMClassifier(
            n_estimators=150, max_depth=4, num_leaves=15, learning_rate=0.05,
            min_child_samples=30, reg_lambda=3.0, n_jobs=-1, verbose=-1, random_state=random_state,
        )
        prop_clf.fit(X_tr, t_dev[tr_idx])
        prop_oof[va_idx] = prop_clf.predict_proba(X_va)[:, 1]

        t_fold = TLearnerUplift(random_state=random_state)
        t_fold.fit(X_tr, t_dev[tr_idx], y_dev[tr_idx])
        mu0_va, mu1_va = t_fold.predict_mu(X_va)
        mu0_oof[va_idx] = mu0_va
        mu1_oof[va_idx] = mu1_va

    # Fit dev preprocessor + propensity + nuisance outcome models for test/inference
    prep_dev = build_preprocessor(pc_cols, factor_cols, encode_mode="onehot", scale_numeric=True)
    X_dev = np.asarray(prep_dev.fit_transform(X_dev_raw), dtype=np.float64)
    X_test = np.asarray(prep_dev.transform(X_test_raw), dtype=np.float64)
    feature_names = extract_feature_names(prep_dev, pc_cols, factor_cols)

    prop_final = LGBMClassifier(
        n_estimators=150, max_depth=4, num_leaves=15, learning_rate=0.05,
        min_child_samples=30, reg_lambda=3.0, n_jobs=-1, verbose=-1, random_state=random_state,
    )
    prop_final.fit(X_dev, t_dev)
    prop_test = prop_final.predict_proba(X_test)[:, 1]

    t_nuisance_final = TLearnerUplift(random_state=random_state)
    t_nuisance_final.fit(X_dev, t_dev, y_dev)
    mu0_test, mu1_test = t_nuisance_final.predict_mu(X_test)

    prop_oof_clipped = np.clip(prop_oof, 0.05, 0.95)
    prop_test_clipped = np.clip(prop_test, 0.05, 0.95)

    propensity_diagnostics = {
        "oof_roc_auc": float(roc_auc_score(t_dev, prop_oof)),
        "test_roc_auc": float(roc_auc_score(t_test, prop_test)),
        "oof_brier_score": float(brier_score_loss(t_dev, prop_oof)),
        "quantiles_oof": {
            "min": float(np.min(prop_oof)),
            "p05": float(np.quantile(prop_oof, 0.05)),
            "p25": float(np.quantile(prop_oof, 0.25)),
            "p50": float(np.quantile(prop_oof, 0.50)),
            "p75": float(np.quantile(prop_oof, 0.75)),
            "p95": float(np.quantile(prop_oof, 0.95)),
            "max": float(np.max(prop_oof)),
        },
        "positivity_violations_below_005": int((prop_oof < 0.05).sum()),
        "positivity_violations_above_095": int((prop_oof > 0.95).sum()),
        "covariate_balance": compute_covariate_balance(X_dev, t_dev, prop_oof_clipped, feature_names),
    }

    # 2. Train & evaluate the 5 Uplift/Causal Models
    model_constructors = {
        "s_learner": ("S-Learner (LightGBM)", "uplift", lambda: SLearnerUplift(random_state), {"learner": "LGBMClassifier", "n_estimators": 200, "max_depth": 5}),
        "t_learner": ("T-Learner (LightGBM)", "uplift", lambda: TLearnerUplift(random_state), {"learner": "LGBMClassifier", "n_estimators": 180, "max_depth": 4}),
        "x_learner": ("X-Learner (Propensity-Weighted)", "uplift", lambda: XLearnerUplift(random_state), {"stage1": "LGBMClassifier", "stage2": "LGBMRegressor"}),
        "uplift_random_forest": ("Uplift Random Forest (Honest GRF)", "uplift", lambda: HonestUpliftRandomForest(random_state), {"n_estimators": 200, "max_depth": 10, "honest": True}),
        "causal_forest_dml": ("Causal Forest DML (EconML)", "causal", lambda: build_causal_forest_dml(cv_folds=cv_folds, random_state=random_state), {"cv": cv_folds, "n_estimators": 240, "max_depth": 10, "honest": True}),
    }

    results: dict[str, Any] = {}
    all_uplift_scores: dict[str, np.ndarray] = {}
    cf_details: dict[str, Any] = {}

    for key, (display_name, family, ctor, hparams) in model_constructors.items():
        t0 = time.perf_counter()
        logger.info("Training uplift/causal model", extra={"extra_fields": {"model": key}})

        # OOF uplift estimation on dev pool
        oof_uplift = np.zeros(len(X_dev), dtype=np.float64)
        for tr_idx, va_idx in skf.split(X_dev_raw, dev_strata):
            prep_f = build_preprocessor(pc_cols, factor_cols, encode_mode="onehot", scale_numeric=True)
            X_tr_f = np.asarray(prep_f.fit_transform(X_dev_raw.iloc[tr_idx]), dtype=np.float64)
            X_va_f = np.asarray(prep_f.transform(X_dev_raw.iloc[va_idx]), dtype=np.float64)
            m_f = ctor()
            if key == "causal_forest_dml":
                m_f.fit(Y=y_dev[tr_idx], T=t_dev[tr_idx], X=X_tr_f)
                oof_uplift[va_idx] = -m_f.effect(X_va_f).ravel()
            else:
                m_f.fit(X_tr_f, t_dev[tr_idx], y_dev[tr_idx])
                oof_uplift[va_idx] = m_f.predict_uplift(X_va_f).ravel()

        # Fit final model on full dev pool
        final_model = ctor()
        if key == "causal_forest_dml":
            final_model.fit(Y=y_dev, T=t_dev, X=X_dev)
            tau_test = final_model.effect(X_test).ravel()
            test_uplift = -tau_test

            # Confidence intervals & standard errors across dev (via final model or OOF) and test
            ci_low_test, ci_high_test = final_model.effect_interval(X_test, alpha=0.05)
            ci_low_test = ci_low_test.ravel()
            ci_high_test = ci_high_test.ravel()
            se_test = np.maximum((ci_high_test - ci_low_test) / (2.0 * 1.95996), 1e-4)

            ci_low_dev, ci_high_dev = final_model.effect_interval(X_dev, alpha=0.05)
            ci_low_dev = ci_low_dev.ravel()
            ci_high_dev = ci_high_dev.ravel()
            se_dev = np.maximum((ci_high_dev - ci_low_dev) / (2.0 * 1.95996), 1e-4)

            ate_test_churn = float(np.mean(tau_test))
            ate_ci_churn = final_model.ate_interval(X_test, alpha=0.05)
            ate_uplift = -ate_test_churn
            ate_uplift_ci_lower = -float(np.atleast_1d(ate_ci_churn[1])[0])
            ate_uplift_ci_upper = -float(np.atleast_1d(ate_ci_churn[0])[0])

            # Feature importance from CausalForestDML
            try:
                fi = np.asarray(final_model.feature_importances_(), dtype=np.float64).ravel()
            except Exception:
                fi = np.asarray(final_model.feature_importances_, dtype=np.float64).ravel()
            fi_order = np.argsort(-fi)[:25]
            causal_fi = [
                {"feature": feature_names[idx], "importance": float(fi[idx])}
                for idx in fi_order
            ]

            cf_details = {
                "ate_churn": ate_test_churn,
                "ate_uplift": ate_uplift,
                "ate_uplift_ci_lower": ate_uplift_ci_lower,
                "ate_uplift_ci_upper": ate_uplift_ci_upper,
                "causal_feature_importance": causal_fi,
                "oof_uplift": oof_uplift,
                "test_uplift": test_uplift,
                "dev_ci_lower": -ci_high_dev,
                "dev_ci_upper": -ci_low_dev,
                "dev_se": se_dev,
                "test_ci_lower": -ci_high_test,
                "test_ci_upper": -ci_low_test,
                "test_se": se_test,
            }
        else:
            final_model.fit(X_dev, t_dev, y_dev)
            test_uplift = final_model.predict_uplift(X_test).ravel()
            ate_uplift = float(np.mean(test_uplift))
            se_ate = float(np.std(test_uplift) / np.sqrt(max(len(test_uplift), 1)))
            ate_uplift_ci_lower = ate_uplift - 1.96 * se_ate
            ate_uplift_ci_upper = ate_uplift + 1.96 * se_ate

        oof_qini = compute_uplift_and_qini(y_dev, t_dev, oof_uplift)
        test_qini = compute_uplift_and_qini(y_test, t_test, test_uplift)

        # Positive-uplift targeting policy evaluated with Doubly Robust AIPW
        oof_dr = compute_dr_policy_value(y_dev, t_dev, prop_oof_clipped, mu0_oof, mu1_oof, (oof_uplift > 0).astype(int))
        test_dr = compute_dr_policy_value(y_test, t_test, prop_test_clipped, mu0_test, mu1_test, (test_uplift > 0).astype(int))

        oof_qini["ate_estimate"] = float(np.mean(oof_uplift))
        oof_qini["ate_ci_lower"] = float(np.mean(oof_uplift) - 1.96 * np.std(oof_uplift) / np.sqrt(max(len(oof_uplift), 1)))
        oof_qini["ate_ci_upper"] = float(np.mean(oof_uplift) + 1.96 * np.std(oof_uplift) / np.sqrt(max(len(oof_uplift), 1)))
        oof_qini.update(oof_dr)

        test_qini["ate_estimate"] = ate_uplift
        test_qini["ate_ci_lower"] = ate_uplift_ci_lower
        test_qini["ate_ci_upper"] = ate_uplift_ci_upper
        test_qini.update(test_dr)

        full_uplift = np.zeros(len(df), dtype=np.float64)
        full_uplift[dev_mask] = oof_uplift
        full_uplift[test_mask] = test_uplift
        all_uplift_scores[key] = full_uplift

        elapsed = time.perf_counter() - t0
        artifact_file = models_path / f"uplift_{key}.joblib"
        joblib.dump(
            {
                "model_key": key,
                "display_name": display_name,
                "preprocessor": prep_dev,
                "model": final_model,
                "pc_cols": pc_cols,
                "factor_cols": factor_cols,
                "feature_names": feature_names,
            },
            artifact_file,
        )

        results[key] = {
            "model_name": key,
            "display_name": display_name,
            "model_family": family,
            "version": "1.0.0",
            "hyperparameters": hparams,
            "artifact_path": str(artifact_file),
            "training_time_sec": round(elapsed, 3),
            "train_samples": int(len(X_dev)),
            "test_samples": int(len(X_test)),
            "cv_oof": oof_qini,
            "test": test_qini,
        }
        logger.info(
            "Completed uplift/causal model",
            extra={
                "extra_fields": {
                    "model": key,
                    "oof_qini": round(oof_qini["qini_coefficient"], 5),
                    "test_qini": round(test_qini["qini_coefficient"], 5),
                    "test_auuc": round(test_qini["auuc"], 4),
                }
            },
        )

    # Save propensity & baseline nuisance bundle
    joblib.dump(
        {
            "preprocessor": prep_dev,
            "propensity_model": prop_final,
            "t_nuisance": t_nuisance_final,
            "pc_cols": pc_cols,
            "factor_cols": factor_cols,
            "feature_names": feature_names,
        },
        models_path / "nuisance_bundle.joblib",
    )

    full_propensity = np.zeros(len(df), dtype=np.float64)
    full_propensity[dev_mask] = prop_oof_clipped
    full_propensity[test_mask] = prop_test_clipped

    full_mu0 = np.zeros(len(df), dtype=np.float64)
    full_mu0[dev_mask] = mu0_oof
    full_mu0[test_mask] = mu0_test

    full_mu1 = np.zeros(len(df), dtype=np.float64)
    full_mu1[dev_mask] = mu1_oof
    full_mu1[test_mask] = mu1_test

    full_ci_low = np.zeros(len(df), dtype=np.float64)
    full_ci_high = np.zeros(len(df), dtype=np.float64)
    full_se = np.zeros(len(df), dtype=np.float64)
    full_ci_low[dev_mask] = cf_details["dev_ci_lower"]
    full_ci_low[test_mask] = cf_details["test_ci_lower"]
    full_ci_high[dev_mask] = cf_details["dev_ci_upper"]
    full_ci_high[test_mask] = cf_details["test_ci_upper"]
    full_se[dev_mask] = cf_details["dev_se"]
    full_se[test_mask] = cf_details["test_se"]

    best_uplift_key = max(results.keys(), key=lambda k: results[k]["cv_oof"]["qini_coefficient"])
    return {
        "best_uplift_model": best_uplift_key,
        "models": results,
        "propensity_diagnostics": propensity_diagnostics,
        "causal_forest_details": {
            "ate_churn": cf_details["ate_churn"],
            "ate_uplift": cf_details["ate_uplift"],
            "ate_uplift_ci_lower": cf_details["ate_uplift_ci_lower"],
            "ate_uplift_ci_upper": cf_details["ate_uplift_ci_upper"],
            "causal_feature_importance": cf_details["causal_feature_importance"],
        },
        "full_arrays": {
            "propensity": full_propensity,
            "mu0_churn": full_mu0,
            "mu1_churn": full_mu1,
            "cf_ci_lower": full_ci_low,
            "cf_ci_upper": full_ci_high,
            "cf_se": full_se,
            "uplift_scores": all_uplift_scores,
        },
        "X_dev_transformed": X_dev,
        "feature_names": feature_names,
    }
