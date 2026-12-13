"""Evaluation metrics for conventional churn prediction, uplift modelling, and causal policy."""

from typing import Any
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, float]]]:
    """Compute Expected Calibration Error (ECE) and reliability curve bins."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    curve: list[dict[str, float]] = []
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_conf = float(y_prob[mask].mean())
            avg_acc = float(y_true[mask].mean())
            ece += (cnt / max(n, 1)) * abs(avg_acc - avg_conf)
            curve.append({
                "bin_mid": float((lo + hi) / 2.0),
                "mean_predicted": avg_conf,
                "fraction_positive": avg_acc,
                "count": cnt,
            })
    return float(ece), curve


def evaluate_churn_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Compute full classification, discrimination, and calibration metrics for churn prediction."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1 - 1e-7)

    # For imbalanced churn (~3.4%), default threshold=0.50 can yield 0 positives;
    # if threshold is None, select F1-optimal threshold or report standard 0.05/base-rate threshold
    if threshold is None:
        candidates = np.linspace(0.02, 0.50, 49)
        best_f1 = -1.0
        best_th = 0.05
        for th in candidates:
            pred = (y_prob >= th).astype(int)
            score = f1_score(y_true, pred, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_th = float(th)
        threshold = best_th

    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    ece, cal_curve = compute_ece(y_true, y_prob, n_bins=10)

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0,
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "ece": float(ece),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "calibration_curve": cal_curve,
    }


def compute_uplift_and_qini(
    y_churn: np.ndarray,
    t: np.ndarray,
    uplift_scores: np.ndarray,
    n_points: int = 20,
) -> dict[str, Any]:
    """
    Compute Qini curve, Qini coefficient, AUUC, and Uplift@K on retention outcome (1 - y_churn).

    uplift_scores: higher means greater expected churn reduction (i.e. retention uplift u(x) = -tau_churn(x)).
    """
    y_churn = np.asarray(y_churn, dtype=np.float64)
    t = np.asarray(t, dtype=int)
    uplift_scores = np.asarray(uplift_scores, dtype=np.float64)

    # Retention indicator: 1 = retained, 0 = churned
    y_ret = 1.0 - y_churn
    n = len(y_ret)

    order = np.argsort(-uplift_scores, kind="mergesort")
    y_sorted = y_ret[order]
    t_sorted = t[order]

    cum_n_t = np.cumsum(t_sorted)
    cum_n_c = np.cumsum(1 - t_sorted)
    cum_r_t = np.cumsum(y_sorted * t_sorted)
    cum_r_c = np.cumsum(y_sorted * (1 - t_sorted))

    # Incremental retained customers (Radcliffe Qini definition)
    with np.errstate(divide="ignore", invalid="ignore"):
        qini_vals = np.where(
            cum_n_c > 0,
            cum_r_t - cum_r_c * (cum_n_t / cum_n_c),
            0.0,
        )
        # Uplift rate at each prefix k
        rate_t = np.where(cum_n_t > 0, cum_r_t / cum_n_t, 0.0)
        rate_c = np.where(cum_n_c > 0, cum_r_c / cum_n_c, 0.0)
        uplift_rate = rate_t - rate_c

    total_n_t = int(t.sum())
    total_n_c = int((1 - t).sum())
    total_inc_ret = float(qini_vals[-1]) if n > 0 else 0.0

    # Random baseline Qini line from (0, 0) to (n, total_inc_ret)
    fractions = np.arange(1, n + 1) / n
    random_qini = fractions * total_inc_ret

    # Area under Qini above random baseline (normalized by n * |total_inc_ret| or n)
    area_model = float(np.trapezoid(np.insert(qini_vals, 0, 0.0), np.insert(fractions, 0, 0.0)))
    area_random = float(0.5 * total_inc_ret)
    # Standard normalized Qini coefficient: area_gain / n (or scaled by optimal)
    qini_gain = area_model - area_random
    # Also compute Uplift Curve cumulative incremental rate * fraction -> AUUC
    cum_uplift_curve = uplift_rate * fractions * n
    area_uplift_curve = float(np.trapezoid(np.insert(cum_uplift_curve, 0, 0.0), np.insert(fractions, 0, 0.0)))
    auuc = float(area_uplift_curve / max(n, 1))
    qini_coeff = float(qini_gain / max(n, 1))

    # Sample curve points for API / charts
    idx_grid = np.unique(np.round(np.linspace(0, n - 1, n_points)).astype(int))
    qini_curve = [{"fraction": 0.0, "model_incremental": 0.0, "random_incremental": 0.0, "uplift_rate": 0.0}]
    for idx in idx_grid:
        frac = float((idx + 1) / n)
        qini_curve.append({
            "fraction": round(frac, 4),
            "model_incremental": float(qini_vals[idx]),
            "random_incremental": float(random_qini[idx]),
            "uplift_rate": float(uplift_rate[idx]),
        })

    def _uplift_at_k(k_frac: float) -> float:
        cutoff = max(1, int(np.floor(k_frac * n)))
        sub_t = t_sorted[:cutoff]
        sub_y = y_sorted[:cutoff]
        nt = int(sub_t.sum())
        nc = int((1 - sub_t).sum())
        if nt == 0 or nc == 0:
            return 0.0
        rt = float(sub_y[sub_t == 1].mean())
        rc = float(sub_y[sub_t == 0].mean())
        return float(rt - rc)

    return {
        "qini_coefficient": qini_coeff,
        "auuc": auuc,
        "total_incremental_retained": total_inc_ret,
        "uplift_at_10": _uplift_at_k(0.10),
        "uplift_at_20": _uplift_at_k(0.20),
        "uplift_at_30": _uplift_at_k(0.30),
        "uplift_at_50": _uplift_at_k(0.50),
        "qini_curve": qini_curve,
        "treated_count": total_n_t,
        "control_count": total_n_c,
    }


def compute_dr_policy_value(
    y_churn: np.ndarray,
    t: np.ndarray,
    propensity: np.ndarray,
    mu0_churn: np.ndarray,
    mu1_churn: np.ndarray,
    policy_treat: np.ndarray,
) -> dict[str, float]:
    """
    Compute Doubly Robust (AIPW) Policy Value in retention space (1 - churn).

    policy_treat: binary array {0, 1} indicating whether policy treats customer i.
    """
    y_ret = 1.0 - np.asarray(y_churn, dtype=np.float64)
    mu0_ret = 1.0 - np.asarray(mu0_churn, dtype=np.float64)
    mu1_ret = 1.0 - np.asarray(mu1_churn, dtype=np.float64)
    t = np.asarray(t, dtype=int)
    pi = np.asarray(policy_treat, dtype=int)
    e = np.clip(np.asarray(propensity, dtype=np.float64), 0.05, 0.95)

    def _aipw_value(action: np.ndarray) -> float:
        mu_pi = np.where(action == 1, mu1_ret, mu0_ret)
        mu_obs = np.where(t == 1, mu1_ret, mu0_ret)
        p_t = np.where(t == 1, e, 1.0 - e)
        match = (t == action).astype(np.float64)
        dr_scores = mu_pi + (match / p_t) * (y_ret - mu_obs)
        return float(np.mean(dr_scores))

    v_policy = _aipw_value(pi)
    v_treat_none = _aipw_value(np.zeros_like(pi))
    v_treat_all = _aipw_value(np.ones_like(pi))

    return {
        "dr_policy_value": v_policy,
        "dr_treat_none_value": v_treat_none,
        "dr_treat_all_value": v_treat_all,
        "dr_gain_over_none": float(v_policy - v_treat_none),
        "dr_gain_over_all": float(v_policy - v_treat_all),
        "target_rate": float(np.mean(pi)),
    }
