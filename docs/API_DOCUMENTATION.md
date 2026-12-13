# REST API Documentation (`/api/v1`)

Base URL (local): `http://localhost:8000/api/v1`  
Interactive Swagger/OpenAPI Docs: `http://localhost:8000/docs`

| Domain | Method & Path | Purpose |
| :--- | :--- | :--- |
| **Health** | `GET /api/v1/health` | Database connectivity & trained model readiness |
| **Dataset** | `GET /api/v1/dataset/summary` | Schema validation report, contingency table, license metadata |
| **Dataset** | `POST /api/v1/dataset/validate` | Re-validate CSV and refresh Parquet cache |
| **Dataset** | `GET /api/v1/dataset/eda` | Split balance, PC stats, factor churn/treatment breakdowns |
| **Customers** | `GET /api/v1/customers` | Paginated, filterable customer table (`segment`, `risk_tier`, `split`, `search`) |
| **Customers** | `GET /api/v1/customers/segments/summary` | Four-quadrant segmentation counts & averages |
| **Customers** | `GET /api/v1/customers/{customer_index}` | Full customer profile, 4 churn models, 5 uplift models, 95% CIs |
| **Models** | `GET /api/v1/models` | Model registry + OOF CV & untouched test metrics |
| **Models** | `POST /api/v1/models/train` | Schedule full background retraining pipeline |
| **Models** | `POST /api/v1/models/{model_name}/activate` | Set active model version in PostgreSQL |
| **Predictions** | `POST /api/v1/predictions/churn` | Score customer (or custom overrides), compute CATE, SHAP, and log history |
| **Predictions** | `POST /api/v1/predictions/batch` | Batch scoring (up to 500 records, missing-value safe) |
| **Predictions** | `GET /api/v1/predictions/history` | Recent real-time prediction audit trail |
| **Causal** | `GET /api/v1/causal/overview` | ATE, CATE histogram, decile outcomes, propensity SMD balance, ablation/sensitivity/stability |
| **Uplift** | `GET /api/v1/uplift/comparison` | Qini curves, AUUC, Uplift@K, DR policy values for all 5 uplift/causal models |
| **Retention** | `GET /api/v1/retention/recommendations` | Default prioritized target queue |
| **Retention** | `POST /api/v1/retention/optimize` | Budget- & cost-constrained targeting policy optimization |
| **Simulator** | `POST /api/v1/simulator/run` | Configurable business ROI simulation + 5%–100% budget sweep curve |
| **Explainability** | `GET /api/v1/explainability/global` | Global churn SHAP + CausalForest importance + CATE surrogate SHAP |
| **Explainability** | `GET /api/v1/explainability/customer/{id}` | Dual local explanation: predictive churn risk vs. causal uplift drivers |
| **Monitoring** | `GET /api/v1/monitoring/status` | PSI/KS covariate drift, score distribution shift, retraining guidance |
| **Reports** | `GET /api/v1/reports/predictions.csv` | Download customer predictions & CATE estimates (CSV) |
| **Reports** | `GET /api/v1/reports/recommendations.csv` | Download prioritized campaign recommendations (CSV) |
| **Reports** | `GET /api/v1/reports/evaluation.json` | Download full evaluation benchmark JSON |
| **Reports** | `GET /api/v1/reports/executive.pdf` | Generate and download ReportLab PDF executive & research report |
