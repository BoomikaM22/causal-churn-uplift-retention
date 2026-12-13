"""Idempotent startup check: seeds PostgreSQL from saved artifacts only if database is empty."""

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.database import SessionLocal, init_db
from app.core.logging import configure_logging, get_logger
from app.models.entities import DatasetMetadata
from scripts.seed_db import seed_database

logger = get_logger(__name__)


def main() -> None:
    configure_logging("INFO")
    init_db()
    db = SessionLocal()
    try:
        count = db.query(DatasetMetadata).count()
    finally:
        db.close()

    if count == 0:
        logger.info("Empty database detected; seeding PostgreSQL from pre-trained artifacts")
        seed_database()
    else:
        logger.info("Database already seeded", extra={"extra_fields": {"dataset_metadata_rows": count}})


if __name__ == "__main__":
    main()
