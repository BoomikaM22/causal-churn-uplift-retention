FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libpq5 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./backend/
COPY data/ ./data/

WORKDIR /app/backend
EXPOSE 8000

CMD ["sh", "-c", "PYTHONPATH=/app/backend python scripts/ensure_seeded.py && PYTHONPATH=/app/backend uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
