"""FastAPI application entry point with structured logging, CORS, and modular v1 routes."""

from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1 import (
    causal,
    customers,
    dataset,
    explainability,
    health,
    models,
    monitoring,
    predictions,
    reports,
    retention,
    simulator,
    uplift,
)
from app.core.config import get_settings
from app.core.database import init_db
from app.core.logging import configure_logging, get_logger

settings = get_settings()
configure_logging(settings.log_level)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing database tables and verifying runtime state")
    try:
        init_db()
    except Exception as exc:
        logger.warning("Database init deferred/failed at startup", extra={"extra_fields": {"error": str(exc)}})
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Full-stack Customer Churn Prediction, Causal Forest (CausalForestDML), "
        "Uplift Modelling, and Retention Strategy Optimization API."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_origin_regex=settings.cors_origin_regex,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled API exception", extra={"extra_fields": {"path": str(request.url.path)}})
    return JSONResponse(status_code=500, content={"detail": "Internal server error", "error": str(exc)})


API_PREFIX = "/api/v1"
for router in [
    health.router,
    dataset.router,
    customers.router,
    models.router,
    predictions.router,
    causal.router,
    uplift.router,
    retention.router,
    simulator.router,
    explainability.router,
    monitoring.router,
    reports.router,
]:
    app.include_router(router, prefix=API_PREFIX)


@app.get("/")
def root():
    return {
        "app": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/api/v1/health",
    }
