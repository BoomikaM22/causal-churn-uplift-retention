# Customer Churn Prediction & Retention Optimization Using Causal Forest and Uplift Modelling

A research-oriented, full-stack AI/ML enterprise application built on the **Orange Belgium Customer Churn Uplift Benchmark** (`n = 11,896`, `178` anonymized features, `t ∈ {0,1}`, `y ∈ {0,1}`). Beyond predicting who will churn, the platform estimates **Individual Treatment Effects (ITE / CATE)** using Double Machine Learning (**CausalForestDML**) and uplift meta-learners (**S/T/X-Learner**, **Uplift Random Forest**) to prioritize retention outreach by incremental retention benefit rather than raw churn risk.

---

## Key Observed Results (Untouched 20% Test Set, n = 2,380)

- **Conventional Churn Discrimination:** XGBoost (`ROC-AUC 0.8674`, `Brier 0.0297`) and LightGBM (`ROC-AUC 0.8615`, `PR-AUC 0.2526`) lead baseline churn prediction.
- **Uplift & Causal Evaluation:** X-Learner (`Qini 0.00486`, `DR Gain +0.844 pp`), T-Learner (`Uplift@20% +2.78 pp`), Honest Uplift Random Forest (`Uplift@20% +2.92 pp`), and CausalForestDML (`ATE +0.249 pp`, `DR Gain +0.599 pp`) outperform S-Learner (`Qini 0.00152`).
- **Policy Allocation (`$5,000` budget, `$15` cost, `$350` LTV):**
  - **Causal Uplift Targeting:** `+3.55` simulated incremental retained, `+0.044 pp` Doubly Robust empirical policy gain.
  - **Conventional Churn-Risk Targeting:** `+1.22` simulated incremental retained, `-0.157 pp` Doubly Robust empirical policy gain (wasted spend on Lost Causes & Sleeping Dogs).

---

## Architecture & Tech Stack

- **Frontend:** React 18, TypeScript, Tailwind CSS, Recharts, Lucide Icons (11 enterprise pages + customer detail profiles)
- **Backend:** Python 3.10+, FastAPI, Pydantic v2, SQLAlchemy 2.0, Scikit-learn, XGBoost, LightGBM, EconML (`CausalForestDML`, `CausalForest`), SHAP, ReportLab
- **Database:** PostgreSQL 16 (9 normalized tables for customers, dataset metadata, model versions, evaluation metrics, predictions, CATE estimates, campaign configs, recommendations, and inference history)

---

## Quick Start

1. **Configure environment:**
   ```bash
   cp .env.example .env
   ```
2. **Create PostgreSQL database:**
   ```bash
   createdb churn_uplift
   ```
3. **Install backend dependencies & run full ML + Causal training pipeline:**
   ```bash
   python3 -m venv backend/.venv
   backend/.venv/bin/pip install -r backend/requirements.txt
   PYTHONPATH=backend backend/.venv/bin/python backend/scripts/train_pipeline.py
   ```
4. **Start FastAPI server:**
   ```bash
   PYTHONPATH=backend backend/.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
5. **Start React frontend:**
   ```bash
   cd frontend && npm install && npm run dev
   ```
   Open `http://localhost:5173`.

---

## Testing

- **Backend (Unit, Validation, Persistence, Causal, API Integration):**
  ```bash
  PYTHONPATH=backend backend/.venv/bin/pytest backend/tests -v
  ```
- **Frontend (Vitest + React Testing Library):**
  ```bash
  cd frontend && npm test
  ```

---

## Documentation Index

- [Dataset Documentation](docs/DATASET_DOCUMENTATION.md)
- [Research Methodology](docs/RESEARCH_METHODOLOGY.md)
- [System Architecture & PostgreSQL Schema](docs/ARCHITECTURE_AND_SCHEMA.md)
- [REST API Documentation](docs/API_DOCUMENTATION.md)
- [Deployment Guide (Vercel + Render + PostgreSQL)](docs/DEPLOYMENT_GUIDE.md)
- [Experimental Results & Limitations](docs/RESULTS_AND_LIMITATIONS.md)
