FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/app/data/artifacts \
    USERS_DB_PATH=/app/data/cache/users.db \
    PORT=7860

COPY pyproject.toml ./
COPY contracts ./contracts
COPY ml ./ml
COPY backend ./backend
COPY data/curated ./data/curated
COPY data/mocks ./data/mocks
COPY scripts ./scripts

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir . \
    && useradd -m -u 1000 appuser \
    && mkdir -p /app/data/artifacts /app/data/cache \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 7860

CMD ["sh", "-c", "python scripts/download_artifacts.py && exec uvicorn backend.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
