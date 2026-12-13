"""Export compact, gzip-compressed real experiment and model artifacts to frontend/api/data/ for Vercel serverless deployment."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.ml.preprocessing import extract_feature_names

PROCESSED_DIR = ROOT / "backend" / "artifacts" / "processed"
MODELS_DIR = ROOT / "backend" / "artifacts" / "models"
OUT_DIR = ROOT / "frontend" / "api" / "data"


def write_gz_json(path: Path, obj: object) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    compressed = gzip.compress(raw, compresslevel=9)
    path.write_bytes(compressed)
    return len(compressed)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    summary = json.loads((PROCESSED_DIR / "experiment_summary.json").read_text())
    df = pd.read_parquet(PROCESSED_DIR / "dataset_validated.parquet")
    insights = pd.read_parquet(PROCESSED_DIR / "customer_insights.parquet")

    # Sort both by customer_index to guarantee aligned indexing (1..11896)
    df = df.sort_values("customer_index").reset_index(drop=True)
    insights = insights.sort_values("customer_index").reset_index(drop=True)
    assert (df["customer_index"].to_numpy() == insights["customer_index"].to_numpy()).all()

    pc_cols = [f"PC{i}" for i in range(1, 160) if f"PC{i}" in df.columns]
    factor_cols = [f"FACTOR{i}" for i in range(1, 19) if f"FACTOR{i}" in df.columns and i != 3]

    # 1. experiment_summary.json.gz
    sz_summary = write_gz_json(OUT_DIR / "experiment_summary.json.gz", summary)

    # 2. eda_summary.json.gz (exact match to GET /api/v1/dataset/eda)
    pc_vars = [
        {
            "feature": c,
            "std": round(float(df[c].std()), 4),
            "mean": round(float(df[c].mean()), 4),
            "min": round(float(df[c].min()), 3),
            "max": round(float(df[c].max()), 3),
        }
        for c in pc_cols[:15]
    ]
    factor_breakdowns = {}
    for fc in factor_cols[:6]:
        grp = (
            df.groupby(fc, observed=False)
            .agg(count=("y", "count"), churn_rate=("y", "mean"), treatment_rate=("t", "mean"))
            .reset_index()
            .sort_values("count", ascending=False)
            .head(8)
        )
        factor_breakdowns[fc] = [
            {
                "level": str(row[fc]),
                "count": int(row["count"]),
                "churn_rate": round(float(row["churn_rate"]), 5),
                "treatment_rate": round(float(row["treatment_rate"]), 5),
            }
            for _, row in grp.iterrows()
        ]
    split_stats = []
    for sp in ["train", "val", "test"]:
        sub = df[df["split"] == sp]
        split_stats.append({
            "split": sp,
            "count": int(len(sub)),
            "treatment_rate": round(float(sub["t"].mean()), 5),
            "churn_rate": round(float(sub["y"].mean()), 5),
        })
    pc1_vals = np.clip(df["PC1"].to_numpy(dtype=float), -10, 20)
    hist_counts, hist_edges = np.histogram(pc1_vals, bins=20)
    pc1_hist = [
        {"bin": f"{hist_edges[i]:.1f} to {hist_edges[i+1]:.1f}", "count": int(hist_counts[i])}
        for i in range(len(hist_counts))
    ]
    eda_summary = {
        "split_stats": split_stats,
        "top_pc_stats": pc_vars,
        "factor_breakdowns": factor_breakdowns,
        "pc1_histogram": pc1_hist,
    }
    sz_eda = write_gz_json(OUT_DIR / "eda_summary.json.gz", eda_summary)

    # 3. customer_insights.json.gz (columnar compact format for fast loading & low size)
    float_cols = [
        "churn_probability", "p_churn_control", "p_churn_treatment", "propensity_score",
        "retention_uplift", "ite_churn", "ci_lower", "ci_upper", "std_error",
        "prob_positive_uplift", "responsiveness_score",
        "s_learner_uplift", "t_learner_uplift", "x_learner_uplift", "uplift_rf_uplift",
        "prob_logistic_regression", "prob_random_forest", "prob_xgboost", "prob_lightgbm",
    ]
    insights_cols = ["customer_index", "split", "t", "y", "segment"] + float_cols
    ins_compact = {}
    for col in insights_cols:
        if col in {"customer_index", "t", "y"}:
            ins_compact[col] = [int(x) for x in insights[col].tolist()]
        elif col in {"split", "segment"}:
            ins_compact[col] = [str(x) for x in insights[col].tolist()]
        elif col == "responsiveness_score":
            ins_compact[col] = [round(float(x), 2) for x in insights[col].tolist()]
        else:
            ins_compact[col] = [round(float(x), 5) for x in insights[col].tolist()]
    sz_insights = write_gz_json(OUT_DIR / "customer_insights.json.gz", ins_compact)

    # 4. customer_features_top.json.gz (PC1..PC20 + FACTOR1..FACTOR18 per customer + prototype)
    top_pcs = [f"PC{i}" for i in range(1, 21)]
    all_factors = [f"FACTOR{i}" for i in range(1, 19)]
    pc_matrix = [[round(float(v), 4) for v in row] for row in df[top_pcs].to_numpy(dtype=float)]
    factor_levels: dict[str, list[str]] = {}
    factor_matrix: dict[str, list[int]] = {}
    for fc in all_factors:
        vals = df[fc].astype(str).tolist()
        uniq = sorted(set(vals))
        idx_map = {v: i for i, v in enumerate(uniq)}
        factor_levels[fc] = uniq
        factor_matrix[fc] = [idx_map[v] for v in vals]

    prototype = {
        "pc": {c: round(float(df[c].median()), 4) for c in top_pcs},
        "factor": {c: str(df[c].mode().iloc[0]) for c in all_factors},
    }
    sz_features = write_gz_json(
        OUT_DIR / "customer_features_top.json.gz",
        {
            "pc_cols": top_pcs,
            "pc_rows": pc_matrix,
            "factor_levels": factor_levels,
            "factor_rows": factor_matrix,
            "prototype": prototype,
        },
    )

    # 5. customer_shap_top.json.gz (exact TreeSHAP for best churn model & CATE surrogate on all 11,896 rows)
    best_churn_key = summary["best_churn_model"]
    churn_art = joblib.load(MODELS_DIR / f"churn_{best_churn_key}.joblib")
    prep = churn_art["pipeline"].named_steps["prep"]
    clf = churn_art["pipeline"].named_steps["clf"]
    churn_feat_names = extract_feature_names(prep, pc_cols, factor_cols)

    feature_cols = pc_cols + factor_cols
    X_all_trans = prep.transform(df[feature_cols])
    if hasattr(X_all_trans, "toarray"):
        X_all_trans = X_all_trans.toarray()
    X_all_trans = np.asarray(X_all_trans, dtype=np.float64)

    churn_explainer = shap.TreeExplainer(clf)
    sv_churn_raw = churn_explainer.shap_values(X_all_trans)
    ev_churn = churn_explainer.expected_value
    if isinstance(sv_churn_raw, list):
        sv_churn = np.asarray(sv_churn_raw[1], dtype=np.float64)
        base_churn = float(np.atleast_1d(ev_churn[1])[0])
    elif isinstance(sv_churn_raw, np.ndarray) and sv_churn_raw.ndim == 3:
        sv_churn = np.asarray(sv_churn_raw[:, :, 1], dtype=np.float64)
        base_churn = float(np.atleast_1d(ev_churn)[1] if len(np.atleast_1d(ev_churn)) > 1 else np.atleast_1d(ev_churn)[0])
    else:
        sv_churn = np.asarray(sv_churn_raw, dtype=np.float64)
        base_churn = float(np.atleast_1d(ev_churn)[0])

    cf_art = joblib.load(MODELS_DIR / "uplift_causal_forest_dml.joblib")
    cate_surr = joblib.load(MODELS_DIR / "cate_surrogate_explainer.joblib")
    cf_prep = cf_art["preprocessor"]
    X_cf_trans = np.asarray(cf_prep.transform(df[feature_cols]), dtype=np.float64)
    cate_feat_names = list(cate_surr["feature_names"])

    cate_explainer = shap.TreeExplainer(cate_surr["surrogate_model"])
    sv_cate = np.asarray(cate_explainer.shap_values(X_cf_trans), dtype=np.float64)
    base_cate = float(np.atleast_1d(cate_explainer.expected_value)[0])

    # Keep unified feature vocabulary for SHAP outputs
    vocab = sorted(set(churn_feat_names) | set(cate_feat_names))
    vocab_idx = {f: i for i, f in enumerate(vocab)}
    churn_to_vocab = [vocab_idx[f] for f in churn_feat_names]
    cate_to_vocab = [vocab_idx[f] for f in cate_feat_names]

    # Store top-10 (feat_vocab_idx, feat_val, shap_val) per customer row
    top_k = 10
    churn_top_idx = np.argsort(-np.abs(sv_churn), axis=1)[:, :top_k]
    cate_top_idx = np.argsort(-np.abs(sv_cate), axis=1)[:, :top_k]

    churn_records = []
    cate_records = []
    for i in range(len(df)):
        c_row = []
        for j in churn_top_idx[i]:
            c_row.append([
                churn_to_vocab[int(j)],
                round(float(X_all_trans[i, j]), 3),
                round(float(sv_churn[i, j]), 5),
            ])
        churn_records.append(c_row)

        u_row = []
        for j in cate_top_idx[i]:
            u_row.append([
                cate_to_vocab[int(j)],
                round(float(X_cf_trans[i, j]), 3),
                round(float(sv_cate[i, j]), 5),
            ])
        cate_records.append(u_row)

    # 6. Fit lightweight exact linear override approximator on real predictions for PC1..PC20 + FACTOR1..FACTOR18
    #    so interactive What-If overrides adjust real churn probs & CATE coherently without heavy ML runtimes.
    X_override_raw = pd.get_dummies(df[top_pcs + ["FACTOR1"]], columns=["FACTOR1"], dtype=float)
    override_cols = list(X_override_raw.columns)
    X_ov = X_override_raw.to_numpy(dtype=np.float64)

    churn_weights = {}
    for mkey in ["logistic_regression", "random_forest", "xgboost", "lightgbm"]:
        y_logodds = np.log(np.clip(insights[f"prob_{mkey}"].to_numpy(), 1e-4, 1 - 1e-4) / (1.0 - np.clip(insights[f"prob_{mkey}"].to_numpy(), 1e-4, 1 - 1e-4)))
        reg = Ridge(alpha=10.0).fit(X_ov, y_logodds)
        churn_weights[mkey] = [round(float(w), 6) for w in reg.coef_]

    reg_uplift = Ridge(alpha=10.0).fit(X_ov, insights["retention_uplift"].to_numpy(dtype=np.float64))
    uplift_weights = [round(float(w), 6) for w in reg_uplift.coef_]

    sz_shap = write_gz_json(
        OUT_DIR / "customer_shap_top.json.gz",
        {
            "vocab": vocab,
            "base_churn_value": round(base_churn, 6),
            "base_cate_value": round(base_cate, 6),
            "churn_top": churn_records,
            "cate_top": cate_records,
            "override_cols": override_cols,
            "churn_logodds_weights": churn_weights,
            "uplift_weights": uplift_weights,
        },
    )

    total_kb = (sz_summary + sz_eda + sz_insights + sz_features + sz_shap) / 1024.0
    print(f"Export complete in {time.perf_counter() - t0:.2f}s")
    print(f"  experiment_summary.json.gz:    {sz_summary/1024:7.1f} KB")
    print(f"  eda_summary.json.gz:           {sz_eda/1024:7.1f} KB")
    print(f"  customer_insights.json.gz:     {sz_insights/1024:7.1f} KB")
    print(f"  customer_features_top.json.gz: {sz_features/1024:7.1f} KB")
    print(f"  customer_shap_top.json.gz:     {sz_shap/1024:7.1f} KB")
    print(f"  TOTAL bundle data:             {total_kb/1024:7.2f} MB")


if __name__ == "__main__":
    main()
