# SupportIQ API image: FastAPI served by uvicorn.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY supportiq ./supportiq
COPY scripts ./scripts

# Bake the deterministic demo data and baseline model into the image,
# so the container answers requests as soon as it starts.
RUN python scripts/generate_demo_data.py && python -m supportiq.train

RUN useradd --create-home --uid 1000 app && chown -R app /app
USER app

ENV PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"

CMD ["sh", "-c", "uvicorn supportiq.api:app --host 0.0.0.0 --port ${PORT}"]
