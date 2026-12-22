FROM python:3.15-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    HF_HOME=/opt/hf \
    PATH="/opt/venv/bin:${PATH}"

# A version tag, not :latest, so a rebuild is the same uv and Dependabot proposes the bump.
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/

WORKDIR /app

# Dependencies in their own layer so code-only changes don't reinstall everything.
COPY pyproject.toml uv.lock* ./
RUN uv sync

# Baked into the image so novelty checks never need network access at runtime/test time. HF_HOME puts it outside
# any home directory, where the non-root user below can read it.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY app ./app
COPY alembic.ini ./alembic.ini
COPY alembic ./alembic
COPY tests ./tests

# Not root. UID 1000 owns /app/data, the SQLite volume: on a host whose data directory root owns, chown it to 1000
# once before running this image.
RUN useradd --uid 1000 --no-create-home --home-dir /app trivia \
    && mkdir -p /app/data \
    && chown -R trivia /app
USER trivia

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
