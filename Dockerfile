# One image for both processes:
#   API:    docker run -p 8000:8000 --env-file .env IMAGE
#   worker: docker run --env-file .env IMAGE python -m voiceagent.agent.worker start
# Runtime only: seeding the demo knowledge base parses PDFs with dev-only tools, so run
# `uv run python scripts/seed_demo.py` from a dev checkout against the same database.
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.14 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-editable

FROM python:3.12-slim
RUN useradd --create-home --uid 1000 app && mkdir /app && chown app:app /app
WORKDIR /app
COPY --from=build --chown=app:app /app/.venv /app/.venv
COPY --chown=app:app alembic.ini ./
COPY --chown=app:app migrations ./migrations
COPY --chown=app:app scripts/retention.py ./scripts/
USER app
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1
# Model files baked in so a worker starts without network downloads:
# VAD + turn detector, and the Piper voice.
RUN python -m voiceagent.agent.worker download-files \
 && python -m piper_tts.download_voices --download-dir models/piper en_US-lessac-medium
EXPOSE 8000
CMD ["uvicorn", "voiceagent.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
