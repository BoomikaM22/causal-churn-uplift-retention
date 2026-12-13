# System Architecture & PostgreSQL Database Schema

## 1. High-Level Architecture

```
┌───────────────────────────────────────────────────────────────────────────┐
│                   React 18 + TypeScript + Tailwind + Recharts             │
│  11 Pages: Executive Dashboard | Customer Analytics | Churn Prediction    │
│  Causal Impact | Uplift Analysis | Retention Opt | Business Simulator     │
│  Model Laboratory | Explainable AI | Model Monitoring | Reports           │
└──────────────────────────────────┬────────────────────────────────────────┘
                                   │ HTTPS / JSON REST + File Downloads
┌──────────────────────────────────▼────────────────────────────────────────┐
│                       FastAPI Backend (Python 3.10+)                      │
│  API Routers (/api/v1/*): dataset, customers, models, predictions,        │
│    causal, uplift, retention, simulator, explainability, monitoring,      │
│    reports                                                                │
│  Services & ML Engine:                                                    │
│    - DataLoader & Validator (schema, types, drift, Parquet cache)         │
│    - Churn Engine (LogReg, RF, XGBoost, LightGBM + Calibration)           │
│    - Uplift & Causal Engine (S/T/X-Learner, UpliftRF, CausalForestDML)    │
│    - Segmentation & Budget-Constrained Retention Optimizer                │
│    - Explainability Engine (SHAP for Churn + Causal CATE Explanations)    │
│    - Monitoring (PSI/KS Drift) & ReportLab PDF Exporter                   │
└──────────┬─────────────────────────────────────────────┬──────────────────┘
           │ SQLAlchemy 2.0 ORM                         │ Joblib / Parquet
┌──────────▼──────────────────────────┐     ┌────────────▼──────────────────┐
│        PostgreSQL Database          │     │   Artifact Store (models/)    │
│  (Local Postgres / Render / Neon;   │     │  Pre-trained pipelines,       │
│   SQLite fallback only in unit test)│     │  SHAP background, metrics JSON│
└─────────────────────────────────────┘     └───────────────────────────────┘
```

## 2. PostgreSQL Database Schema

All tables are defined via SQLAlchemy 2.0 ORM (`backend/app/models/entities.py`) and managed cleanly with schema migration support. No PII or sensitive personal fields are stored; customers are identified strictly by synthetic/anonymized `customer_index` (`1..11896`).

1. **`dataset_metadata`**
   - `id` (PK, Integer), `name` (String), `source_file` (String), `row_count` (Integer), `feature_count` (Integer), `treatment_rate` (Float), `churn_rate` (Float), `control_churn_rate` (Float), `treated_churn_rate` (Float), `constant_columns` (JSONB/JSON), `validation_report` (JSONB/JSON), `created_at` (DateTime).
2. **`customers`**
   - `id` (PK, Integer), `customer_index` (Unique Index, Integer), `split` (String: `'train' | 'val' | 'test'`), `t` (Integer: 0/1), `y` (Integer: 0/1), `pc_features` (JSONB/JSON: PC1..PC160), `factor_features` (JSONB/JSON: FACTOR1..FACTOR18), `created_at` (DateTime).
3. **`model_versions`**
   - `id` (PK, Integer), `model_name` (String), `model_family` (String: `'churn' | 'uplift' | 'causal'`), `version` (String), `is_active` (Boolean), `hyperparameters` (JSON), `artifact_path` (String), `training_time_sec` (Float), `train_samples` (Integer), `test_samples` (Integer), `created_at` (DateTime).
4. **`evaluation_metrics`**
   - `id` (PK, Integer), `model_version_id` (FK → `model_versions.id`), `split` (String: `'cv_oof' | 'test'`), `accuracy` (Float, nullable), `precision` (Float, nullable), `recall` (Float, nullable), `f1_score` (Float, nullable), `roc_auc` (Float, nullable), `pr_auc` (Float, nullable), `brier_score` (Float, nullable), `ece` (Float, nullable), `confusion_matrix` (JSON, nullable), `qini_coefficient` (Float, nullable), `auuc` (Float, nullable), `uplift_at_10` (Float, nullable), `uplift_at_20` (Float, nullable), `uplift_at_30` (Float, nullable), `uplift_at_50` (Float, nullable), `ate_estimate` (Float, nullable), `ate_ci_lower` (Float, nullable), `ate_ci_upper` (Float, nullable), `dr_policy_value` (Float, nullable), `extra_curves` (JSON), `created_at` (DateTime).
5. **`prediction_results`**
   - `id` (PK, Integer), `customer_id` (FK → `customers.id`, indexed), `model_version_id` (FK → `model_versions.id`), `churn_probability` (Float), `risk_tier` (String: `'Low' | 'Medium' | 'High'`), `predicted_label` (Integer), `model_scores` (JSON), `created_at` (DateTime).
6. **`treatment_effect_estimates`**
   - `id` (PK, Integer), `customer_id` (FK → `customers.id`, indexed), `model_version_id` (FK → `model_versions.id`), `propensity_score` (Float), `p_churn_control` (Float), `p_churn_treatment` (Float), `ite_churn` (Float), `retention_uplift` (Float), `ci_lower` (Float), `ci_upper` (Float), `std_error` (Float), `segment` (String: `'Persuadables' | 'Sure Things' | 'Lost Causes' | 'Sleeping Dogs'`), `created_at` (DateTime).
7. **`campaign_configurations`**
   - `id` (PK, Integer), `name` (String), `budget` (Float), `intervention_cost` (Float), `customer_ltv` (Float), `target_fraction` (Float), `strategy` (String: `'causal_uplift' | 'churn_risk' | 'random'`), `notes` (Text), `created_at` (DateTime).
8. **`retention_recommendations`**
   - `id` (PK, Integer), `customer_id` (FK → `customers.id`, indexed), `campaign_id` (FK → `campaign_configurations.id`, nullable), `segment` (String), `priority_rank` (Integer), `expected_incremental_benefit` (Float), `net_expected_value` (Float), `recommended_action` (String), `is_targeted` (Boolean), `created_at` (DateTime).
9. **`prediction_history`**
   - `id` (PK, Integer), `customer_index` (Integer, nullable), `request_payload` (JSON), `churn_probability` (Float), `retention_uplift` (Float), `segment` (String), `recommended_action` (String), `latency_ms` (Float), `created_at` (DateTime).

## 3. Implementation Roadmap (Phased Execution)

- **Phase 1: Methodology, Architecture & Schema** *(Current)*
- **Phase 2: Backend Environment, PostgreSQL & Data Pipeline**
  - Set up Python 3.10 `.venv`, install FastAPI, SQLAlchemy, psycopg2, EconML, CausalML/Uplift, SHAP, XGBoost, LightGBM, ReportLab, Pytest.
  - Provision local PostgreSQL (or verify Postgres service + SQLAlchemy models).
  - Build & unit-test `data_loader.py`, EDA statistics generator, Parquet cache, and stratified splitter.
- **Phase 3: ML, Uplift & Causal Inference Engine**
  - Train & evaluate 4 churn models (LR, RF, XGB, LGBM) + calibration on OOF & untouched test set.
  - Train & evaluate 5 uplift/causal models (S/T/X-Learner, UpliftRF, CausalForestDML) with cross-fitting, propensity checks, Qini/AUUC/Uplift@K, and DR policy value.
  - Run segmentation, sensitivity, ablation, and stability experiments; persist models and populate PostgreSQL.
- **Phase 4: FastAPI Services, Optimization, XAI & Backend Tests**
  - Implement all modular REST routers, budget optimizer, SHAP + causal CATE explanations, PSI/KS drift monitoring, CSV/PDF reports.
  - Run full unit, model, causal, persistence, and API integration test suites.
- **Phase 5: React + TypeScript + Tailwind Enterprise Frontend**
  - Scaffold Vite + React + TS + Tailwind + Recharts + Lucide Icons.
  - Build all 11 application pages with real backend data, interactive simulations, loading/error states, and customer detail views.
  - Write and run Vitest component tests.
- **Phase 6: End-to-End Integration & Browser Verification**
  - Launch PostgreSQL + FastAPI + React dev/preview servers and verify all 11 pages and API flows interactively in the browser.
- **Phase 7: Deployment Configs & Complete Documentation**
  - Create Dockerfiles, `render.yaml`/`railway.toml`, `vercel.json`, `.env.example`, `README.md`, `API_DOCUMENTATION.md`, `DEPLOYMENT_GUIDE.md`, and `RESULTS_AND_LIMITATIONS.md` using strictly observed experimental metrics.
