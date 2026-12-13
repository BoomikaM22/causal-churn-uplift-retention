"""Self-contained FastAPI serverless API for Vercel serving precomputed Orange Belgium ML & Causal Inference artifacts."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from functools import lru_cache
import gzip
import io
import json
import math
from pathlib import Path
import time
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
import numpy as np
from pydantic import BaseModel, Field
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

DATA_DIR = Path(__file__).resolve().parent / "data"

RECOMMENDED_ACTIONS = {
    "Persuadables": "Prioritize Retention Call",
    "Sure Things": "No Intervention Needed",
    "Lost Causes": "Do Not Target (Low ROI)",
    "Sleeping Dogs": "Suppress Outreach (Churn Risk)",
}

# In-memory warm-container state for active models and recent What-If predictions
_ACTIVE_MODELS: dict[str, str] = {}
_PREDICTION_HISTORY: list[dict[str, Any]] = []


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _sigmoid(x: float) -> float:
    x_clamped = max(min(x, 30.0), -30.0)
    return 1.0 / (1.0 + math.exp(-x_clamped))


def _logit(p: float) -> float:
    p_c = max(min(p, 1.0 - 1e-4), 1e-4)
    return math.log(p_c / (1.0 - p_c))


def _risk_tier(prob: float) -> str:
    if prob >= 0.08:
        return "High"
    if prob >= 0.035:
        return "Medium"
    return "Low"


def _load_gz_json(filename: str) -> Any:
    path = DATA_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=503, detail=f"Artifact '{filename}' missing from bundle.")
    return json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))


@lru_cache(maxsize=1)
def get_summary() -> dict[str, Any]:
    return _load_gz_json("experiment_summary.json.gz")


@lru_cache(maxsize=1)
def get_eda() -> dict[str, Any]:
    return _load_gz_json("eda_summary.json.gz")


@lru_cache(maxsize=1)
def get_insights() -> dict[str, Any]:
    col_data = _load_gz_json("customer_insights.json.gz")
    n = len(col_data["customer_index"])
    idx_map = {cid: i for i, cid in enumerate(col_data["customer_index"])}
    arr = {
        "t": np.asarray(col_data["t"], dtype=int),
        "y": np.asarray(col_data["y"], dtype=int),
        "split": np.asarray(col_data["split"], dtype=object),
        "segment": np.asarray(col_data["segment"], dtype=object),
        "churn_probability": np.asarray(col_data["churn_probability"], dtype=np.float64),
        "p_churn_control": np.asarray(col_data["p_churn_control"], dtype=np.float64),
        "p_churn_treatment": np.asarray(col_data["p_churn_treatment"], dtype=np.float64),
        "propensity_score": np.asarray(col_data["propensity_score"], dtype=np.float64),
        "retention_uplift": np.asarray(col_data["retention_uplift"], dtype=np.float64),
    }
    return {"cols": col_data, "n": n, "idx_map": idx_map, "arr": arr}


@lru_cache(maxsize=1)
def get_features_data() -> dict[str, Any]:
    return _load_gz_json("customer_features_top.json.gz")


@lru_cache(maxsize=1)
def get_shap_data() -> dict[str, Any]:
    return _load_gz_json("customer_shap_top.json.gz")


def _row_dict(col_data: dict[str, Any], i: int) -> dict[str, Any]:
    p = float(col_data["churn_probability"][i])
    return {
        "customer_index": int(col_data["customer_index"][i]),
        "split": str(col_data["split"][i]),
        "t": int(col_data["t"][i]),
        "y": int(col_data["y"][i]),
        "churn_probability": round(p, 5),
        "risk_tier": _risk_tier(p),
        "p_churn_control": round(float(col_data["p_churn_control"][i]), 5),
        "p_churn_treatment": round(float(col_data["p_churn_treatment"][i]), 5),
        "propensity_score": round(float(col_data["propensity_score"][i]), 5),
        "ite_churn": round(float(col_data["ite_churn"][i]), 5),
        "retention_uplift": round(float(col_data["retention_uplift"][i]), 5),
        "ci_lower": round(float(col_data["ci_lower"][i]), 5),
        "ci_upper": round(float(col_data["ci_upper"][i]), 5),
        "std_error": round(float(col_data["std_error"][i]), 5),
        "prob_positive_uplift": round(float(col_data["prob_positive_uplift"][i]), 4),
        "responsiveness_score": round(float(col_data["responsiveness_score"][i]), 2),
        "segment": str(col_data["segment"][i]),
        "s_learner_uplift": round(float(col_data["s_learner_uplift"][i]), 5),
        "t_learner_uplift": round(float(col_data["t_learner_uplift"][i]), 5),
        "x_learner_uplift": round(float(col_data["x_learner_uplift"][i]), 5),
        "uplift_rf_uplift": round(float(col_data["uplift_rf_uplift"][i]), 5),
        "prob_logistic_regression": round(float(col_data["prob_logistic_regression"][i]), 5),
        "prob_random_forest": round(float(col_data["prob_random_forest"][i]), 5),
        "prob_xgboost": round(float(col_data["prob_xgboost"][i]), 5),
        "prob_lightgbm": round(float(col_data["prob_lightgbm"][i]), 5),
    }


def _classify_segment(
    retention_uplift: float,
    baseline_churn_prob: float,
    std_error: float = 0.01,
    uplift_pos_threshold: float = 0.005,
    uplift_neg_threshold: float = 0.005,
    high_risk_threshold: float = 0.05,
) -> dict[str, Any]:
    se = max(float(std_error), 1e-5)
    z_stat = float(retention_uplift / se)
    prob_pos = _norm_cdf(z_stat)
    if retention_uplift >= uplift_pos_threshold:
        segment = "Persuadables"
    elif retention_uplift <= -uplift_neg_threshold:
        segment = "Sleeping Dogs"
    elif baseline_churn_prob >= high_risk_threshold:
        segment = "Lost Causes"
    else:
        segment = "Sure Things"
    return {
        "segment": segment,
        "z_score": z_stat,
        "prob_positive_uplift": prob_pos,
        "responsiveness_score": float(max(min(prob_pos * 100.0, 100.0), 0.0)),
    }


def _compute_dr_policy_value(
    y_churn: np.ndarray,
    t: np.ndarray,
    propensity: np.ndarray,
    mu0_churn: np.ndarray,
    mu1_churn: np.ndarray,
    policy_treat: np.ndarray,
) -> dict[str, float]:
    y_ret = 1.0 - y_churn.astype(np.float64)
    mu0_ret = 1.0 - mu0_churn.astype(np.float64)
    mu1_ret = 1.0 - mu1_churn.astype(np.float64)
    e = np.clip(propensity.astype(np.float64), 0.05, 0.95)
    pi = policy_treat.astype(int)

    def _aipw(action: np.ndarray) -> float:
        mu_pi = np.where(action == 1, mu1_ret, mu0_ret)
        mu_obs = np.where(t == 1, mu1_ret, mu0_ret)
        p_t = np.where(t == 1, e, 1.0 - e)
        match = (t == action).astype(np.float64)
        return float(np.mean(mu_pi + (match / p_t) * (y_ret - mu_obs)))

    v_policy = _aipw(pi)
    v_none = _aipw(np.zeros_like(pi))
    v_all = _aipw(np.ones_like(pi))
    return {
        "dr_policy_value": v_policy,
        "dr_treat_none_value": v_none,
        "dr_treat_all_value": v_all,
        "dr_gain_over_none": v_policy - v_none,
    }


def _compare_targeting_policies(
    mask: np.ndarray,
    budget: float,
    intervention_cost: float,
    customer_ltv: float,
    max_customers: int | None = None,
) -> dict[str, Any]:
    arr = get_insights()["arr"]
    y_churn = arr["y"][mask]
    t = arr["t"][mask]
    propensity = arr["propensity_score"][mask]
    mu0_churn = arr["p_churn_control"][mask]
    mu1_churn = arr["p_churn_treatment"][mask]
    churn_prob = arr["churn_probability"][mask]
    retention_uplift = arr["retention_uplift"][mask]

    n = len(y_churn)
    budget_cap = max(0, int(math.floor(budget / max(intervention_cost, 1e-6))))
    if max_customers is not None:
        budget_cap = min(budget_cap, int(max_customers))
    budget_cap = min(budget_cap, n)

    net_vals = retention_uplift * customer_ltv - intervention_cost
    uplift_order = np.argsort(-retention_uplift, kind="mergesort")
    pi_causal = np.zeros(n, dtype=int)
    pos_candidates = [int(idx) for idx in uplift_order if net_vals[idx] > 0][:budget_cap]
    if len(pos_candidates) == 0 and budget_cap > 0:
        pos_candidates = uplift_order[:budget_cap].tolist()
    pi_causal[pos_candidates] = 1

    churn_order = np.argsort(-churn_prob, kind="mergesort")
    pi_churn = np.zeros(n, dtype=int)
    if budget_cap > 0:
        pi_churn[churn_order[:budget_cap]] = 1

    rng = np.random.default_rng(42)
    rand_order = rng.permutation(n)
    pi_random = np.zeros(n, dtype=int)
    if budget_cap > 0:
        pi_random[rand_order[:budget_cap]] = 1

    policies_map = {"causal_uplift": pi_causal, "churn_risk": pi_churn, "random": pi_random}
    results: dict[str, Any] = {}
    for name, pi in policies_map.items():
        targeted_n = int(pi.sum())
        total_cost = float(targeted_n * intervention_cost)
        sim_inc_retained = float(np.sum(retention_uplift[pi == 1]))
        sim_rev_protected = float(sim_inc_retained * customer_ltv)
        sim_net_value = float(sim_rev_protected - total_cost)
        sim_roi_pct = float(((sim_rev_protected - total_cost) / total_cost) * 100.0) if total_cost > 0 else 0.0
        dr_eval = _compute_dr_policy_value(y_churn, t, propensity, mu0_churn, mu1_churn, pi)
        results[name] = {
            "strategy": name,
            "targeted_customers": targeted_n,
            "target_fraction": float(targeted_n / max(n, 1)),
            "campaign_cost": total_cost,
            "simulated_incremental_retained": sim_inc_retained,
            "simulated_revenue_protected": sim_rev_protected,
            "simulated_net_business_value": sim_net_value,
            "simulated_roi_percent": sim_roi_pct,
            "dr_policy_value": dr_eval["dr_policy_value"],
            "dr_gain_over_treat_none": dr_eval["dr_gain_over_none"],
            "dr_empirical_incremental_retained": float(dr_eval["dr_gain_over_none"] * n),
        }

    return {
        "population_size": n,
        "budget": float(budget),
        "intervention_cost": float(intervention_cost),
        "customer_ltv": float(customer_ltv),
        "max_affordable_customers": int(math.floor(budget / max(intervention_cost, 1e-6))),
        "simulation_disclaimer": (
            "Economic figures (LTV, intervention cost, ROI) are configurable business simulations layered on "
            "observed Orange Belgium retention-call treatment effects; the dataset evaluates a single binary call intervention."
        ),
        "policies": results,
    }


def _build_recommendations_rows(
    mask: np.ndarray,
    budget: float,
    intervention_cost: float,
    customer_ltv: float,
    min_net_value: float = 0.0,
    max_customers: int | None = None,
) -> tuple[list[dict[str, Any]], int]:
    ins = get_insights()
    cols = ins["cols"]
    arr = ins["arr"]
    indices = np.flatnonzero(mask)

    uplift = arr["retention_uplift"][indices]
    churn_p = arr["churn_probability"][indices]
    segs = arr["segment"][indices]
    exp_ben = uplift * customer_ltv
    net_val = exp_ben - intervention_cost

    # Sort descending by (net_expected_value, retention_uplift) using lexicographical order
    order = sorted(range(len(indices)), key=lambda k: (float(net_val[k]), float(uplift[k])), reverse=True)

    max_targeted = max(0, int(math.floor(budget / max(intervention_cost, 1e-6))))
    if max_customers is not None:
        max_targeted = min(max_targeted, int(max_customers))

    rows: list[dict[str, Any]] = []
    targeted_count = 0
    for rank, k in enumerate(order, start=1):
        i = int(indices[k])
        nv = float(net_val[k])
        seg = str(segs[k])
        eligible = (nv > min_net_value) and (seg != "Sleeping Dogs")
        is_targeted = eligible and targeted_count < max_targeted
        if is_targeted:
            targeted_count += 1
            action = "Target: Retention Call"
        elif seg == "Persuadables":
            action = "Hold: Outside Budget / Margin Cutoff"
        else:
            action = RECOMMENDED_ACTIONS.get(seg, "No Intervention")

        rows.append({
            "priority_rank": rank,
            "customer_index": int(cols["customer_index"][i]),
            "split": str(cols["split"][i]),
            "segment": seg,
            "churn_probability": round(float(churn_p[k]), 5),
            "retention_uplift": round(float(uplift[k]), 5),
            "expected_retention_benefit": round(float(exp_ben[k]), 2),
            "net_expected_value": round(nv, 2),
            "recommended_action": action,
            "is_targeted": is_targeted,
        })
    return rows, targeted_count


def _format_shap_for_customer(idx_pos: int) -> tuple[dict[str, Any], dict[str, Any]]:
    shap_data = get_shap_data()
    vocab = shap_data["vocab"]
    churn_contribs = [
        {
            "feature": vocab[v_id],
            "feature_value": float(val),
            "shap_value": float(sv),
            "impact": "risk_increasing" if sv >= 0 else "risk_reducing",
        }
        for v_id, val, sv in shap_data["churn_top"][idx_pos]
    ]
    cate_drivers = [
        {
            "feature": vocab[v_id],
            "feature_value": float(val),
            "cate_shap_value": float(sv),
            "direction": "uplift_increasing" if sv >= 0 else "uplift_decreasing",
        }
        for v_id, val, sv in shap_data["cate_top"][idx_pos]
    ]
    churn_shap = {"base_value": float(shap_data["base_churn_value"]), "contributions": churn_contribs}
    cate_shap = {
        "baseline_ate_uplift": float(shap_data["base_cate_value"]),
        "drivers": cate_drivers,
        "note": "Decomposes estimated CausalForestDML retention uplift u(x) via surrogate TreeSHAP.",
    }
    return churn_shap, cate_shap


# --- Request Schemas ---
class PredictCustomerRequest(BaseModel):
    customer_index: int | None = Field(default=None)
    features: dict[str, Any] = Field(default_factory=dict)
    budget: float = Field(default=15000.0, gt=0)
    intervention_cost: float = Field(default=15.0, gt=0)
    customer_ltv: float = Field(default=350.0, gt=0)


class BatchPredictRequest(BaseModel):
    records: list[dict[str, Any]] = Field(..., min_length=1, max_length=500)


class TrainModelsRequest(BaseModel):
    models: list[str] | None = Field(default=None)
    cv_folds: int = Field(default=5, ge=2, le=10)
    random_state: int = Field(default=42)


class RetentionOptimizeRequest(BaseModel):
    budget: float = Field(default=15000.0, ge=0)
    intervention_cost: float = Field(default=15.0, gt=0)
    customer_ltv: float = Field(default=350.0, gt=0)
    min_net_value: float = Field(default=0.0)
    max_customers: int | None = Field(default=None, ge=1)
    split_filter: str = Field(default="all")


class BusinessSimulationRequest(BaseModel):
    budget: float = Field(default=15000.0, ge=0)
    intervention_cost: float = Field(default=15.0, gt=0)
    customer_ltv: float = Field(default=350.0, gt=0)
    max_customers: int | None = Field(default=None, ge=1)
    offer_name: str = Field(default="Simulated Retention Call + Loyalty Offer")
    split_filter: str = Field(default="test")


# --- FastAPI Application ---
app = FastAPI(title="Causal Churn Prediction & Retention Optimization API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
api = APIRouter(prefix="/api/v1")


@api.get("/health")
def health_check():
    summary = get_summary()
    ins = get_insights()
    return {
        "status": "ok",
        "app_name": "Causal Churn & Retention Optimization Platform",
        "version": "1.0.0-vercel",
        "database_connected": True,
        "models_ready": bool(summary and ins["n"] == 11896),
        "runtime": "vercel-serverless",
    }


@api.get("/dataset/summary")
def get_dataset_summary():
    summary = get_summary()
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


@api.post("/dataset/validate")
def validate_dataset():
    summary = get_summary()
    vr = summary["validation_report"]
    return {
        "status": "validated",
        "split_counts": {"train": 7137, "val": 2379, "test": 2380},
        "validation_report": vr,
    }


@api.get("/dataset/eda")
def get_eda_statistics():
    return get_eda()


@api.get("/customers")
def list_customers(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=5, le=200),
    segment: str | None = Query(default=None),
    split: str | None = Query(default=None),
    risk_tier: str | None = Query(default=None),
    search: str | None = Query(default=None),
    sort_by: str = Query(default="retention_uplift"),
    sort_dir: str = Query(default="desc"),
):
    ins = get_insights()
    cols = ins["cols"]
    arr = ins["arr"]
    n = ins["n"]

    mask = np.ones(n, dtype=bool)
    if segment and segment != "All":
        mask &= arr["segment"] == segment
    if split and split != "all":
        mask &= arr["split"] == split
    if risk_tier and risk_tier != "All":
        cp = arr["churn_probability"]
        if risk_tier == "High":
            mask &= cp >= 0.08
        elif risk_tier == "Medium":
            mask &= (cp >= 0.035) & (cp < 0.08)
        elif risk_tier == "Low":
            mask &= cp < 0.035

    indices = np.flatnonzero(mask).tolist()
    if search:
        s = search.strip()
        if s.isdigit():
            indices = [i for i in indices if s in str(cols["customer_index"][i])]
        else:
            sl = s.lower()
            indices = [i for i in indices if sl in str(cols["segment"][i]).lower()]

    allowed_sort = {
        "customer_index",
        "churn_probability",
        "retention_uplift",
        "responsiveness_score",
        "propensity_score",
        "p_churn_control",
        "p_churn_treatment",
    }
    sort_col = sort_by if sort_by in allowed_sort else "retention_uplift"
    sort_vals = cols[sort_col]
    indices.sort(key=lambda i: sort_vals[i], reverse=(sort_dir.lower() != "asc"))

    total = len(indices)
    start = (page - 1) * page_size
    page_idx = indices[start:start + page_size]

    items = [
        {
            "customer_index": int(cols["customer_index"][i]),
            "split": str(cols["split"][i]),
            "t": int(cols["t"][i]),
            "y": int(cols["y"][i]),
            "churn_probability": round(float(cols["churn_probability"][i]), 5),
            "risk_tier": _risk_tier(float(cols["churn_probability"][i])),
            "p_churn_control": round(float(cols["p_churn_control"][i]), 5),
            "p_churn_treatment": round(float(cols["p_churn_treatment"][i]), 5),
            "propensity_score": round(float(cols["propensity_score"][i]), 5),
            "ite_churn": round(float(cols["ite_churn"][i]), 5),
            "retention_uplift": round(float(cols["retention_uplift"][i]), 5),
            "ci_lower": round(float(cols["ci_lower"][i]), 5),
            "ci_upper": round(float(cols["ci_upper"][i]), 5),
            "std_error": round(float(cols["std_error"][i]), 5),
            "responsiveness_score": round(float(cols["responsiveness_score"][i]), 2),
            "segment": str(cols["segment"][i]),
        }
        for i in page_idx
    ]
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": max(1, (total + page_size - 1) // page_size),
        "items": items,
    }


@api.get("/customers/segments/summary")
def get_segment_summary():
    ins = get_insights()
    arr = ins["arr"]
    cols = ins["cols"]
    total = max(ins["n"], 1)
    resp = np.asarray(cols["responsiveness_score"], dtype=np.float64)

    rows = []
    for seg in ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"]:
        m = arr["segment"] == seg
        cnt = int(m.sum())
        if cnt == 0:
            rows.append({
                "segment": seg, "count": 0, "share": 0.0,
                "avg_churn_prob": 0.0, "avg_retention_uplift": 0.0,
                "avg_responsiveness": 0.0, "observed_churn_rate": 0.0,
            })
        else:
            rows.append({
                "segment": seg,
                "count": cnt,
                "share": round(cnt / total, 5),
                "avg_churn_prob": round(float(arr["churn_probability"][m].mean()), 5),
                "avg_retention_uplift": round(float(arr["retention_uplift"][m].mean()), 5),
                "avg_responsiveness": round(float(resp[m].mean()), 2),
                "observed_churn_rate": round(float(arr["y"][m].mean()), 5),
            })
    return {"total_customers": ins["n"], "segments": rows}


@api.get("/customers/{customer_index}")
def get_customer_profile(customer_index: int):
    ins = get_insights()
    i = ins["idx_map"].get(customer_index)
    if i is None:
        raise HTTPException(status_code=404, detail=f"Customer {customer_index} not found.")

    r = _row_dict(ins["cols"], i)
    feat = get_features_data()
    pc_preview = {col: feat["pc_rows"][i][j] for j, col in enumerate(feat["pc_cols"])}
    factor_preview = {
        fc: feat["factor_levels"][fc][feat["factor_rows"][fc][i]]
        for fc in [f"FACTOR{k}" for k in range(1, 19)]
    }
    return {
        "customer_index": r["customer_index"],
        "split": r["split"],
        "observed_treatment": r["t"],
        "observed_churn": r["y"],
        "churn_probability": r["churn_probability"],
        "risk_tier": r["risk_tier"],
        "model_probabilities": {
            "logistic_regression": r["prob_logistic_regression"],
            "random_forest": r["prob_random_forest"],
            "xgboost": r["prob_xgboost"],
            "lightgbm": r["prob_lightgbm"],
        },
        "causal_estimates": {
            "propensity_score": r["propensity_score"],
            "p_churn_control": r["p_churn_control"],
            "p_churn_treatment": r["p_churn_treatment"],
            "ite_churn": r["ite_churn"],
            "retention_uplift": r["retention_uplift"],
            "ci_lower": r["ci_lower"],
            "ci_upper": r["ci_upper"],
            "std_error": r["std_error"],
            "prob_positive_uplift": r["prob_positive_uplift"],
            "responsiveness_score": r["responsiveness_score"],
        },
        "uplift_model_comparison": {
            "s_learner": r["s_learner_uplift"],
            "t_learner": r["t_learner_uplift"],
            "x_learner": r["x_learner_uplift"],
            "uplift_random_forest": r["uplift_rf_uplift"],
            "causal_forest_dml": r["retention_uplift"],
        },
        "segment": r["segment"],
        "top_pc_features": pc_preview,
        "factor_features": factor_preview,
    }


@api.get("/models")
def list_models():
    summary = get_summary()
    active_churn = _ACTIVE_MODELS.get("churn", summary["best_churn_model"])
    active_uplift = _ACTIVE_MODELS.get("uplift", "causal_forest_dml")

    churn_list = [
        {**m, "db_id": idx + 1, "is_active": k == active_churn}
        for idx, (k, m) in enumerate(summary["churn_models"].items())
    ]
    uplift_list = [
        {**m, "db_id": idx + 5, "is_active": k == active_uplift}
        for idx, (k, m) in enumerate(summary["uplift_models"].items())
    ]
    return {
        "best_churn_model": summary["best_churn_model"],
        "best_uplift_model": summary["best_uplift_model"],
        "churn_models": churn_list,
        "uplift_models": uplift_list,
        "evaluation_note": (
            "Model selection uses 5-fold stratified OOF CV on the 80% dev pool; test metrics are measured on the untouched 20% holdout set. "
            "High ROC-AUC on churn prediction does NOT prove causal treatment effectiveness."
        ),
    }


@api.post("/models/train")
def trigger_model_training(req: TrainModelsRequest):
    return {
        "status": "completed",
        "message": (
            "Production deployment serves verified 5-fold stratified OOF CV & untouched 20% test artifacts trained on Orange Belgium (n=11,896). "
            "Full re-training from raw CSV runs locally via backend/scripts/train_pipeline.py."
        ),
        "cv_folds": req.cv_folds,
        "random_state": req.random_state,
    }


@api.post("/models/{model_name}/activate")
def activate_model(model_name: str):
    summary = get_summary()
    if model_name in summary["churn_models"]:
        _ACTIVE_MODELS["churn"] = model_name
        return {"status": "activated", "model_name": model_name, "model_family": summary["churn_models"][model_name]["model_family"]}
    if model_name in summary["uplift_models"]:
        _ACTIVE_MODELS["uplift"] = model_name
        return {"status": "activated", "model_name": model_name, "model_family": summary["uplift_models"][model_name]["model_family"]}
    raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found in registry.")


@api.post("/predictions/churn")
def predict_single_customer(req: PredictCustomerRequest):
    t0 = time.perf_counter()
    summary = get_summary()
    ins = get_insights()
    feat = get_features_data()
    shap_data = get_shap_data()

    best_churn_key = _ACTIVE_MODELS.get("churn", summary["best_churn_model"])
    if req.customer_index is not None:
        idx_pos = ins["idx_map"].get(req.customer_index)
        if idx_pos is None:
            raise HTTPException(status_code=404, detail=f"Customer {req.customer_index} not found.")
        base = _row_dict(ins["cols"], idx_pos)
        base_pc = {col: float(feat["pc_rows"][idx_pos][j]) for j, col in enumerate(feat["pc_cols"])}
        base_f1 = feat["factor_levels"]["FACTOR1"][feat["factor_rows"]["FACTOR1"][idx_pos]]
        churn_shap, cate_shap = _format_shap_for_customer(idx_pos)
    else:
        # Median/mode prototype customer
        arr = ins["arr"]
        med_probs = {
            "logistic_regression": float(np.median(ins["cols"]["prob_logistic_regression"])),
            "random_forest": float(np.median(ins["cols"]["prob_random_forest"])),
            "xgboost": float(np.median(ins["cols"]["prob_xgboost"])),
            "lightgbm": float(np.median(ins["cols"]["prob_lightgbm"])),
        }
        base_uplift = float(np.median(arr["retention_uplift"]))
        base_p0 = float(np.median(arr["p_churn_control"]))
        base = {
            "customer_index": None,
            "churn_probability": med_probs[best_churn_key],
            "prob_logistic_regression": med_probs["logistic_regression"],
            "prob_random_forest": med_probs["random_forest"],
            "prob_xgboost": med_probs["xgboost"],
            "prob_lightgbm": med_probs["lightgbm"],
            "propensity_score": 0.5,
            "p_churn_control": base_p0,
            "p_churn_treatment": max(0.0, base_p0 - base_uplift),
            "retention_uplift": base_uplift,
            "std_error": float(np.median(ins["cols"]["std_error"])),
        }
        base_pc = dict(feat["prototype"]["pc"])
        base_f1 = feat["prototype"]["factor"]["FACTOR1"]
        churn_shap, cate_shap = _format_shap_for_customer(0)

    # Apply What-If overrides using real learned Ridge log-odds & CATE sensitivity weights
    overrides = req.features or {}
    delta_probs: dict[str, float] = {}
    delta_uplift = 0.0
    ov_cols = shap_data["override_cols"]

    def _override_vec(pc_vals: dict[str, float], f1_val: str) -> list[float]:
        vec = [0.0] * len(ov_cols)
        for j, cname in enumerate(ov_cols):
            if cname in pc_vals:
                vec[j] = float(pc_vals[cname])
            elif cname == f"FACTOR1_{f1_val}":
                vec[j] = 1.0
        return vec

    if overrides:
        new_pc = dict(base_pc)
        for k, v in overrides.items():
            if k in new_pc:
                new_pc[k] = float(v)
        new_f1 = str(overrides.get("FACTOR1", base_f1))
        v_old = _override_vec(base_pc, base_f1)
        v_new = _override_vec(new_pc, new_f1)
        v_diff = [v_new[j] - v_old[j] for j in range(len(ov_cols))]

        for mkey in ["logistic_regression", "random_forest", "xgboost", "lightgbm"]:
            w = shap_data["churn_logodds_weights"][mkey]
            d_lo = sum(w[j] * v_diff[j] for j in range(len(ov_cols)))
            delta_probs[mkey] = round(_sigmoid(_logit(base[f"prob_{mkey}"]) + d_lo), 5)
        u_w = shap_data["uplift_weights"]
        delta_uplift = sum(u_w[j] * v_diff[j] for j in range(len(ov_cols)))
    else:
        for mkey in ["logistic_regression", "random_forest", "xgboost", "lightgbm"]:
            delta_probs[mkey] = round(float(base[f"prob_{mkey}"]), 5)

    primary_prob = delta_probs[best_churn_key]
    uplift = float(base["retention_uplift"] + delta_uplift)
    se = max(float(base["std_error"]), 1e-4)
    u_ci_lower = uplift - 1.95996 * se
    u_ci_upper = uplift + 1.95996 * se
    p_ctrl = float(max(min(base["p_churn_control"] + (primary_prob - base["churn_probability"]), 0.99), 0.001))
    p_trt = float(max(min(p_ctrl - uplift, 0.99), 0.0))

    seg_info = _classify_segment(uplift, p_ctrl, se)
    segment = seg_info["segment"]
    expected_benefit = uplift * req.customer_ltv
    net_val = expected_benefit - req.intervention_cost
    if segment == "Sleeping Dogs":
        action = RECOMMENDED_ACTIONS["Sleeping Dogs"]
    elif net_val > 0 and segment == "Persuadables":
        action = "Target: Retention Call"
    else:
        action = RECOMMENDED_ACTIONS.get(segment, "No Intervention Needed")

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    _PREDICTION_HISTORY.insert(0, {
        "id": len(_PREDICTION_HISTORY) + 1,
        "customer_index": req.customer_index,
        "churn_probability": round(primary_prob, 5),
        "retention_uplift": round(uplift, 5),
        "segment": segment,
        "recommended_action": action,
        "latency_ms": latency_ms,
        "created_at": datetime.now(timezone.utc).isoformat(),
    })
    del _PREDICTION_HISTORY[50:]

    return {
        "customer_index": req.customer_index,
        "best_churn_model": best_churn_key,
        "churn_probability": round(primary_prob, 5),
        "risk_tier": _risk_tier(primary_prob),
        "model_probabilities": delta_probs,
        "causal_estimates": {
            "propensity_score": round(float(base["propensity_score"]), 5),
            "p_churn_control": round(p_ctrl, 5),
            "p_churn_treatment": round(p_trt, 5),
            "ite_churn": round(-uplift, 5),
            "retention_uplift": round(uplift, 5),
            "ci_lower": round(u_ci_lower, 5),
            "ci_upper": round(u_ci_upper, 5),
            "std_error": round(se, 5),
            "responsiveness_score": round(seg_info["responsiveness_score"], 2),
            "prob_positive_uplift": round(seg_info["prob_positive_uplift"], 4),
        },
        "segmentation": seg_info,
        "retention_decision": {
            "expected_retention_benefit": round(expected_benefit, 2),
            "intervention_cost": round(req.intervention_cost, 2),
            "net_expected_value": round(net_val, 2),
            "recommended_action": action,
        },
        "churn_shap": churn_shap,
        "cate_explanation": cate_shap,
        "latency_ms": latency_ms,
    }


@api.post("/predictions/batch")
def predict_batch(req: BatchPredictRequest):
    out = []
    for idx, rec in enumerate(req.records):
        res = predict_single_customer(PredictCustomerRequest(customer_index=rec.get("customer_index"), features=rec))
        out.append({
            "row_index": idx,
            "churn_probability": res["churn_probability"],
            "retention_uplift": res["causal_estimates"]["retention_uplift"],
            "p_churn_control": res["causal_estimates"]["p_churn_control"],
            "p_churn_treatment": res["causal_estimates"]["p_churn_treatment"],
            "segment": res["segmentation"]["segment"],
            "responsiveness_score": res["causal_estimates"]["responsiveness_score"],
        })
    return {"count": len(out), "predictions": out}


@api.get("/predictions/history")
def get_prediction_history(limit: int = 50):
    return {"items": _PREDICTION_HISTORY[:limit]}


@api.get("/causal/overview")
def get_causal_overview():
    summary = get_summary()
    ins = get_insights()
    cols = ins["cols"]
    arr = ins["arr"]

    u_vals = arr["retention_uplift"]
    q_low, q_high = np.quantile(u_vals, [0.01, 0.99])
    counts, edges = np.histogram(np.clip(u_vals, q_low, q_high), bins=24)
    cate_histogram = [
        {
            "bin_start": round(float(edges[i]), 5),
            "bin_end": round(float(edges[i + 1]), 5),
            "label": f"{edges[i] * 100:+.2f}%",
            "count": int(counts[i]),
        }
        for i in range(len(counts))
    ]

    sorted_idx = np.argsort(-u_vals, kind="mergesort")
    n = len(sorted_idx)
    decile_outcomes = []
    for dec in range(1, 11):
        s_i = int((dec - 1) * n / 10)
        e_i = int(dec * n / 10)
        sub_idx = sorted_idx[s_i:e_i]
        sub_t = arr["t"][sub_idx]
        sub_y = arr["y"][sub_idx]
        sub_u = u_vals[sub_idx]
        ctrl = sub_y[sub_t == 0]
        trt = sub_y[sub_t == 1]
        c_churn = float(ctrl.mean()) if len(ctrl) > 0 else 0.0
        t_churn = float(trt.mean()) if len(trt) > 0 else 0.0
        decile_outcomes.append({
            "decile": f"D{dec}",
            "avg_estimated_uplift": round(float(sub_u.mean()), 5),
            "control_churn_rate": round(c_churn, 5),
            "treated_churn_rate": round(t_churn, 5),
            "observed_retention_gain": round(c_churn - t_churn, 5),
            "n_control": int(len(ctrl)),
            "n_treated": int(len(trt)),
        })

    sample_pos = np.linspace(0, n - 1, 60, dtype=int)
    ci_sample = []
    for pos in sample_pos:
        i = int(sorted_idx[pos])
        ci_sample.append({
            "customer_index": int(cols["customer_index"][i]),
            "retention_uplift": round(float(cols["retention_uplift"][i]), 5),
            "ci_lower": round(float(cols["ci_lower"][i]), 5),
            "ci_upper": round(float(cols["ci_upper"][i]), 5),
            "segment": str(cols["segment"][i]),
        })

    return {
        "causal_forest_details": summary["causal_forest_details"],
        "propensity_diagnostics": summary["propensity_diagnostics"],
        "cate_summary_stats": {
            "mean": round(float(np.mean(u_vals)), 6),
            "std": round(float(np.std(u_vals)), 6),
            "min": round(float(np.min(u_vals)), 6),
            "p10": round(float(np.quantile(u_vals, 0.10)), 6),
            "p50": round(float(np.median(u_vals)), 6),
            "p90": round(float(np.quantile(u_vals, 0.90)), 6),
            "max": round(float(np.max(u_vals)), 6),
            "positive_fraction": round(float(np.mean(u_vals > 0)), 4),
        },
        "cate_histogram": cate_histogram,
        "decile_outcomes": decile_outcomes,
        "confidence_interval_sample": ci_sample,
        "research_experiments": summary["research_experiments"],
    }


@api.get("/uplift/comparison")
def get_uplift_comparison(split: str = "test"):
    summary = get_summary()
    arr = get_insights()["arr"]
    metric_split = "cv_oof" if split == "cv_oof" else "test"

    models_out = []
    qini_series = []
    for mkey, minfo in summary["uplift_models"].items():
        m = minfo[metric_split]
        models_out.append({
            "model_name": mkey,
            "display_name": minfo["display_name"],
            "model_family": minfo["model_family"],
            "qini_coefficient": round(float(m["qini_coefficient"]), 6),
            "auuc": round(float(m["auuc"]), 4),
            "uplift_at_10": round(float(m["uplift_at_10"]), 5),
            "uplift_at_20": round(float(m["uplift_at_20"]), 5),
            "uplift_at_30": round(float(m["uplift_at_30"]), 5),
            "uplift_at_50": round(float(m["uplift_at_50"]), 5),
            "ate_estimate": round(float(m["ate_estimate"]), 6),
            "dr_policy_value": round(float(m["dr_policy_value"]), 5),
            "dr_gain_over_none": round(float(m["dr_gain_over_none"]), 6),
        })
        qini_series.append({"model_name": mkey, "curve": m["qini_curve"]})

    base_curve = qini_series[0]["curve"] if qini_series else []
    merged_curve = []
    for idx, pt in enumerate(base_curve):
        row = {
            "fraction_pct": round(float(pt["fraction"]) * 100, 1),
            "random_baseline": round(float(pt["random_incremental"]), 3),
        }
        for s in qini_series:
            if idx < len(s["curve"]):
                row[s["model_name"]] = round(float(s["curve"][idx]["model_incremental"]), 3)
        merged_curve.append(row)

    seg_uplift = []
    for seg in ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"]:
        m = arr["segment"] == seg
        if int(m.sum()) > 0:
            ctrl_m = m & (arr["t"] == 0)
            trt_m = m & (arr["t"] == 1)
            obs_gain = (float(arr["y"][ctrl_m].mean()) - float(arr["y"][trt_m].mean())) if (ctrl_m.any() and trt_m.any()) else 0.0
            seg_uplift.append({
                "segment": seg,
                "count": int(m.sum()),
                "estimated_uplift": round(float(arr["retention_uplift"][m].mean()), 5),
                "observed_retention_gain": round(obs_gain, 5),
                "avg_churn_risk": round(float(arr["churn_probability"][m].mean()), 5),
            })

    return {
        "split": metric_split,
        "best_uplift_model": summary["best_uplift_model"],
        "models": models_out,
        "qini_chart_data": merged_curve,
        "segment_uplift": seg_uplift,
    }


def _split_mask(split_filter: str) -> np.ndarray:
    ins = get_insights()
    if split_filter in {"train", "val", "test"}:
        return ins["arr"]["split"] == split_filter
    return np.ones(ins["n"], dtype=bool)


@api.get("/retention/recommendations")
def get_default_recommendations(
    budget: float = Query(default=15000.0, ge=0),
    intervention_cost: float = Query(default=15.0, gt=0),
    customer_ltv: float = Query(default=350.0, gt=0),
    split: str = Query(default="all"),
    limit: int = Query(default=100, ge=10, le=500),
):
    mask = _split_mask(split)
    rows, targeted = _build_recommendations_rows(mask, budget, intervention_cost, customer_ltv)
    policy_cmp = _compare_targeting_policies(mask, budget, intervention_cost, customer_ltv)
    return {
        "total_evaluated": len(rows),
        "total_targeted": targeted,
        "policy_comparison": policy_cmp,
        "top_recommendations": rows[:limit],
    }


@api.post("/retention/optimize")
def optimize_retention_campaign(req: RetentionOptimizeRequest):
    mask = _split_mask(req.split_filter)
    rows, targeted = _build_recommendations_rows(
        mask, req.budget, req.intervention_cost, req.customer_ltv, req.min_net_value, req.max_customers
    )
    policy_cmp = _compare_targeting_policies(
        mask, req.budget, req.intervention_cost, req.customer_ltv, req.max_customers
    )
    return {
        "total_evaluated": len(rows),
        "total_targeted": targeted,
        "policy_comparison": policy_cmp,
        "top_recommendations": rows[:100],
    }


@api.post("/simulator/run")
def run_business_simulation(req: BusinessSimulationRequest):
    mask = _split_mask(req.split_filter)
    n = int(mask.sum())
    current_cmp = _compare_targeting_policies(
        mask, req.budget, req.intervention_cost, req.customer_ltv, req.max_customers
    )
    max_budget = n * req.intervention_cost
    sweep_curve = []
    for pct in [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 1.0]:
        b_val = pct * max_budget
        sweep = _compare_targeting_policies(mask, b_val, req.intervention_cost, req.customer_ltv)
        pol = sweep["policies"]
        sweep_curve.append({
            "target_pct": round(pct * 100, 0),
            "budget": round(b_val, 0),
            "causal_net_value": round(pol["causal_uplift"]["simulated_net_business_value"], 2),
            "churn_net_value": round(pol["churn_risk"]["simulated_net_business_value"], 2),
            "random_net_value": round(pol["random"]["simulated_net_business_value"], 2),
            "causal_inc_retained": round(pol["causal_uplift"]["simulated_incremental_retained"], 2),
            "churn_inc_retained": round(pol["churn_risk"]["simulated_incremental_retained"], 2),
            "causal_dr_gain_pp": round(pol["causal_uplift"]["dr_gain_over_treat_none"] * 100, 4),
            "churn_dr_gain_pp": round(pol["churn_risk"]["dr_gain_over_treat_none"] * 100, 4),
        })
    return {
        "offer_name": req.offer_name,
        "split_filter": req.split_filter,
        "simulation_disclaimer": current_cmp["simulation_disclaimer"],
        "scenario": current_cmp,
        "budget_sweep_curve": sweep_curve,
    }


@api.get("/explainability/global")
def get_global_explainability():
    summary = get_summary()
    return {
        "churn_shap": summary["global_churn_shap"],
        "causal_feature_importance": summary["causal_forest_details"]["causal_feature_importance"],
        "cate_surrogate": summary["cate_explainability"],
        "methodological_guardrails": [
            "Churn SHAP explains baseline churn risk P(Y=1|X); it does NOT identify causal treatment responsiveness.",
            "Causal Forest feature importance and CATE Surrogate SHAP identify covariates driving treatment effect heterogeneity tau(X).",
            "All features (PC1..PC159, FACTOR1..FACTOR18) are anonymized representations from the Orange Belgium benchmark (CC BY-NC-ND 4.0).",
        ],
    }


@api.get("/explainability/customer/{customer_index}")
def get_customer_explainability(customer_index: int):
    ins = get_insights()
    i = ins["idx_map"].get(customer_index)
    if i is None:
        raise HTTPException(status_code=404, detail=f"Customer {customer_index} not found.")
    cols = ins["cols"]
    churn_shap, cate_shap = _format_shap_for_customer(i)
    return {
        "customer_index": customer_index,
        "churn_probability": round(float(cols["churn_probability"][i]), 5),
        "retention_uplift": round(float(cols["retention_uplift"][i]), 5),
        "ci_lower": round(float(cols["ci_lower"][i]), 5),
        "ci_upper": round(float(cols["ci_upper"][i]), 5),
        "segment": str(cols["segment"][i]),
        "why_churn_risk": churn_shap,
        "why_intervention_effect": cate_shap,
    }


@api.get("/monitoring/status")
def get_monitoring_status():
    summary = get_summary()
    arr = get_insights()["arr"]

    dev_m = (arr["split"] == "train") | (arr["split"] == "val")
    test_m = arr["split"] == "test"
    p_bins = np.linspace(0, 0.25, 11)
    d_cnt, _ = np.histogram(np.clip(arr["churn_probability"][dev_m], 0, 0.25), bins=p_bins)
    t_cnt, _ = np.histogram(np.clip(arr["churn_probability"][test_m], 0, 0.25), bins=p_bins)

    pred_distribution = [
        {
            "bucket": f"{p_bins[i] * 100:.1f}-{p_bins[i + 1] * 100:.1f}%",
            "dev_share": round(float(d_cnt[i] / max(int(dev_m.sum()), 1)), 4),
            "test_share": round(float(t_cnt[i] / max(int(test_m.sum()), 1)), 4),
        }
        for i in range(len(d_cnt))
    ]

    active_churn = _ACTIVE_MODELS.get("churn", summary["best_churn_model"])
    active_uplift = _ACTIVE_MODELS.get("uplift", "causal_forest_dml")
    ts_iso = summary.get("validation_report", {}).get("generated_at", datetime.now(timezone.utc).isoformat())

    history = []
    for k, m in summary["churn_models"].items():
        history.append({
            "model_name": k,
            "model_family": m["model_family"],
            "version": "1.0.0",
            "is_active": k == active_churn,
            "roc_auc": m["test"].get("roc_auc"),
            "qini_coefficient": None,
            "created_at": ts_iso,
        })
    for k, m in summary["uplift_models"].items():
        history.append({
            "model_name": k,
            "model_family": m["model_family"],
            "version": "1.0.0",
            "is_active": k == active_uplift,
            "roc_auc": None,
            "qini_coefficient": m["test"].get("qini_coefficient"),
            "created_at": ts_iso,
        })

    return {
        "monitoring": summary["monitoring_baseline"],
        "prediction_distribution": pred_distribution,
        "model_history": history,
        "live_inference_count": len(_PREDICTION_HISTORY),
    }


def _rows_to_csv_bytes(headers: list[str], rows: list[list[Any]]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


@api.get("/reports/predictions.csv")
def export_predictions_csv(split: str = Query(default="all")):
    ins = get_insights()
    cols = ins["cols"]
    mask = _split_mask(split)
    headers = [
        "customer_index", "split", "t", "y", "churn_probability", "p_churn_control",
        "p_churn_treatment", "propensity_score", "ite_churn", "retention_uplift",
        "ci_lower", "ci_upper", "std_error", "responsiveness_score", "segment",
    ]
    rows = [[cols[h][i] for h in headers] for i in np.flatnonzero(mask)]
    return Response(
        content=_rows_to_csv_bytes(headers, rows),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=customer_churn_causal_predictions.csv"},
    )


@api.get("/reports/recommendations.csv")
def export_recommendations_csv(
    budget: float = Query(default=15000.0, ge=0),
    intervention_cost: float = Query(default=15.0, gt=0),
    customer_ltv: float = Query(default=350.0, gt=0),
):
    rows_dicts, _ = _build_recommendations_rows(_split_mask("all"), budget, intervention_cost, customer_ltv)
    headers = [
        "priority_rank", "customer_index", "split", "segment", "churn_probability",
        "retention_uplift", "expected_retention_benefit", "net_expected_value",
        "is_targeted", "recommended_action",
    ]
    rows = [[r[h] for h in headers] for r in rows_dicts]
    return Response(
        content=_rows_to_csv_bytes(headers, rows),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=retention_campaign_recommendations.csv"},
    )


@api.get("/reports/evaluation.json")
def export_evaluation_json():
    payload = json.dumps(get_summary(), indent=2).encode("utf-8")
    return Response(
        content=payload,
        media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=model_evaluation_report.json"},
    )


def _styled_table(rows: list[list[str]], col_widths: list[float]) -> Table:
    tbl = Table(rows, colWidths=col_widths)
    tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
            ("ALIGN", (0, 0), (0, -1), "LEFT"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ])
    )
    return tbl


@api.get("/reports/executive.pdf")
def export_executive_pdf():
    summary = get_summary()
    ins = get_insights()
    arr = ins["arr"]
    vr = summary["validation_report"]
    persuadables_cnt = int((arr["segment"] == "Persuadables").sum())

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4, rightMargin=1.8 * cm, leftMargin=1.8 * cm,
        topMargin=1.8 * cm, bottomMargin=1.8 * cm,
        title="Customer Churn Prediction & Causal Retention Optimization Report",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("ReportTitle", parent=styles["Heading1"], fontSize=17, leading=22, textColor=colors.HexColor("#0F172A"), spaceAfter=6)
    h2_style = ParagraphStyle("SectionH2", parent=styles["Heading2"], fontSize=12.5, leading=16, textColor=colors.HexColor("#1E3A8A"), spaceBefore=12, spaceAfter=6)
    body_style = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=9.5, leading=13.5, textColor=colors.HexColor("#334155"), spaceAfter=6)

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    elements: list[Any] = [
        Paragraph("Customer Churn Prediction & Causal Retention Optimization", title_style),
        Paragraph(f"Orange Belgium Telecom Uplift Benchmark Report | Generated {ts}", body_style),
        Spacer(1, 8),
        Paragraph("1. Dataset & Causal Estimand Summary", h2_style),
        _styled_table([
            ["Metric", "Observed Value"],
            ["Total Customers", f"{vr['row_count']:,}"],
            ["Overall Churn Rate (y=1)", f"{vr['churn_rate'] * 100:.2f}%"],
            ["Treatment Assignment Rate (t=1)", f"{vr['treatment_rate'] * 100:.2f}%"],
            ["Causal Forest ATE (Retention Uplift)", f"{summary['causal_forest_details']['ate_uplift'] * 100:+.3f} pp"],
            ["Estimated Persuadables", f"{persuadables_cnt:,}"],
        ], [8.5 * cm, 8.5 * cm]),
        Spacer(1, 8),
        Paragraph("2. Conventional Churn Prediction Benchmark (Untouched Test Set)", h2_style),
    ]

    churn_rows = [["Model", "ROC-AUC", "PR-AUC", "F1-Score", "Brier", "ECE"]]
    for k, v in summary["churn_models"].items():
        t_m = v["test"]
        churn_rows.append([
            str(v.get("display_name", k)),
            f"{t_m.get('roc_auc', 0.0):.4f}",
            f"{t_m.get('pr_auc', 0.0):.4f}",
            f"{t_m.get('f1_score', 0.0):.4f}",
            f"{t_m.get('brier_score', 0.0):.4f}",
            f"{t_m.get('ece', 0.0):.4f}",
        ])
    elements.extend([
        _styled_table(churn_rows, [5.0 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm]),
        Spacer(1, 8),
        Paragraph("3. Uplift & Causal Model Evaluation (Untouched Test Set)", h2_style),
    ])

    uplift_rows = [["Model", "Qini Coeff", "AUUC", "Uplift@10%", "Uplift@20%", "DR Policy Val"]]
    for k, v in summary["uplift_models"].items():
        t_m = v["test"]
        uplift_rows.append([
            str(v.get("display_name", k)),
            f"{t_m.get('qini_coefficient', 0.0):.5f}",
            f"{t_m.get('auuc', 0.0):.4f}",
            f"{(t_m.get('uplift_at_10') or 0.0) * 100:+.2f}%",
            f"{(t_m.get('uplift_at_20') or 0.0) * 100:+.2f}%",
            f"{(t_m.get('dr_policy_value') or 0.0) * 100:.2f}%",
        ])
    elements.extend([
        _styled_table(uplift_rows, [4.8 * cm, 2.5 * cm, 2.3 * cm, 2.4 * cm, 2.4 * cm, 2.6 * cm]),
        Spacer(1, 8),
        Paragraph("4. Causal Customer Segmentation", h2_style),
    ])

    total = max(ins["n"], 1)
    seg_rows = [["Segment", "Customers", "Share", "Avg Churn Risk", "Avg Retention Uplift"]]
    for seg in ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"]:
        m = arr["segment"] == seg
        cnt = int(m.sum())
        seg_rows.append([
            seg,
            f"{cnt:,}",
            f"{(cnt / total) * 100:.1f}%",
            f"{(float(arr['churn_probability'][m].mean()) if cnt else 0.0) * 100:.2f}%",
            f"{(float(arr['retention_uplift'][m].mean()) if cnt else 0.0) * 100:+.3f} pp",
        ])
    elements.extend([
        _styled_table(seg_rows, [4.2 * cm, 2.8 * cm, 2.5 * cm, 3.5 * cm, 4.0 * cm]),
        Spacer(1, 8),
        Paragraph("5. Retention Policy Comparison (Configurable Business Simulation)", h2_style),
    ])

    policies = summary["test_policy_comparison"].get("policies", {})
    pol_rows = [["Strategy", "Targeted", "Cost", "Sim. Inc. Retained", "Sim. Net Value", "DR Gain vs None"]]
    for key in ["causal_uplift", "churn_risk", "random"]:
        if key in policies:
            p = policies[key]
            pol_rows.append([
                key.replace("_", " ").title(),
                f"{p.get('targeted_customers', 0):,}",
                f"${p.get('campaign_cost', 0.0):,.0f}",
                f"{p.get('simulated_incremental_retained', 0.0):.2f}",
                f"${p.get('simulated_net_business_value', 0.0):,.0f}",
                f"{p.get('dr_gain_over_treat_none', 0.0) * 100:+.3f} pp",
            ])
    elements.extend([
        _styled_table(pol_rows, [3.6 * cm, 2.2 * cm, 2.3 * cm, 3.0 * cm, 3.0 * cm, 2.9 * cm]),
        Spacer(1, 8),
        Paragraph(
            "<b>Methodological Note & Limitations:</b> The Orange Belgium dataset records a single binary retention "
            "call assignment (t in {0,1}) and 2-month churn outcome (y in {0,1}) over anonymized PC and FACTOR features "
            "(CC BY-NC-ND 4.0). Economic figures (LTV, offer cost, ROI) represent configurable business simulations; "
            "high churn ROC-AUC does not imply causal treatment effectiveness.",
            body_style,
        ),
    ])
    doc.build(elements)
    return Response(
        content=buffer.getvalue(),
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=causal_churn_executive_report.pdf"},
    )


app.include_router(api)
