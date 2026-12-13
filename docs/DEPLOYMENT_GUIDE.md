# Deployment Guide (Vercel + Render/Railway + Managed PostgreSQL)

## 1. Local Development Setup

### Prerequisites
- Python 3.10+ (`libomp` installed on macOS via `brew install libomp` for XGBoost/LightGBM)
- Node.js 20+ & npm
- PostgreSQL 16+

### Steps
1. **Environment variables:**
   ```bash
   cp .env.example .env
   ```
2. **PostgreSQL database:**
   ```bash
   createdb churn_uplift
   ```
3. **Backend setup & training:**
   ```bash
   python3 -m venv backend/.venv
   backend/.venv/bin/pip install -r backend/requirements.txt
   PYTHONPATH=backend backend/.venv/bin/python backend/scripts/train_pipeline.py
   ```
4. **Run FastAPI backend:**
   ```bash
   PYTHONPATH=backend backend/.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
5. **Run React frontend:**
   ```bash
   cd frontend && npm install && npm run dev
   ```

## 2. Production Deployment

### Database (Managed PostgreSQL — Neon / Supabase / Render Postgres)
1. Provision a PostgreSQL 16 database instance.
2. Copy the `postgresql+psycopg2://...` connection string (do not commit credentials).

### Backend (Render or Railway)
1. Use the provided `render.yaml` or `backend/Dockerfile`.
2. Set environment variables in the host dashboard:
   - `DATABASE_URL`: Managed PostgreSQL URL
   - `CORS_ORIGINS`: Your Vercel production URL (e.g. `https://causal-retain.vercel.app`)
   - `ENVIRONMENT`: `production`
3. On initial deploy (or one-off job), run `PYTHONPATH=backend python backend/scripts/train_pipeline.py` to generate artifacts and seed PostgreSQL.

### Frontend (Vercel)
1. Import the repository in Vercel with Root Directory set to `frontend`.
2. Framework preset: `Vite`. Build command: `npm run build`. Output directory: `dist`.
3. Set Environment Variable:
   - `VITE_API_BASE_URL`: `https://<your-render-backend>.onrender.com/api/v1`
4. `frontend/vercel.json` handles SPA client-side routing rewrites automatically.
