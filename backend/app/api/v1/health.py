"""Health check and system readiness endpoints."""

from fastapi import APIRouter

from app.core.config import get_settings
from app.core.database import check_db_connection
from app.services.ml_store import get_ml_store

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check():
    settings = get_settings()
    store = get_ml_store()
    db_ok = check_db_connection()
    artifacts_ready = store.is_ready()
    return {
        "status": "ok" if (db_ok and artifacts_ready) else "degraded",
        "app_name": settings.app_name,
        "version": settings.app_version,
        "database_connected": db_ok,
        "models_ready": artifacts_ready,
    }
