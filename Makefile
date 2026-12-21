# Common commands. Recipes are plain uv/docker calls, so they work from
# PowerShell, cmd and POSIX shells alike. `make help` lists them.

.DEFAULT_GOAL := help
.PHONY: help setup up down migrate seed models api worker call \
        lint format typecheck test test-int check evals image

help:  ## Show this list
	@uv run python -c "import re; [print(f'  {m[0]:<10} {m[1]}') for m in re.findall(r'^([a-z-]+):.*?## (.*)$$', open('Makefile', encoding='utf-8').read(), re.M)]"

# --- first run ---------------------------------------------------------------------
setup: up  ## One-time setup: services, dependencies, migrations, demo data, model files
	uv sync
	uv run python -c "import pathlib, shutil; p = pathlib.Path('.env'); p.exists() or shutil.copy('.env.example', p)"
	uv run python scripts/gen_secrets.py
	uv run alembic upgrade head
	uv run python scripts/seed_demo.py
	$(MAKE) models

models:  ## Download VAD/turn detector files and the Piper voice
	uv run python -m voiceagent.agent.worker download-files
	uv run python -m piper_tts.download_voices --download-dir models/piper en_US-lessac-medium

# --- services and data -------------------------------------------------------------
up:  ## Start Postgres, Redis and LiveKit
	docker compose up -d --wait

down:  ## Stop the services (data volume is kept)
	docker compose down

migrate:  ## Apply database migrations
	uv run alembic upgrade head

seed:  ## Load the demo salon scenario and knowledge base
	uv run python scripts/seed_demo.py

# --- run ---------------------------------------------------------------------------
api:  ## Run the API on http://localhost:8000
	uv run uvicorn voiceagent.api.app:create_app --factory --reload --no-access-log

worker:  ## Run the voice agent worker (dev mode)
	uv run python -m voiceagent.agent.worker dev

call:  ## Synthetic call through a real LiveKit room (no microphone needed)
	uv run python scripts/synthetic_call.py

# --- quality -----------------------------------------------------------------------
lint:  ## ruff check and format check
	uv run ruff check .
	uv run ruff format --check .

format:  ## Auto-fix lint issues and format the code
	uv run ruff check --fix .
	uv run ruff format .

typecheck:  ## mypy (strict)
	uv run mypy src

test:  ## Unit tests
	uv run pytest

test-int:  ## Integration tests (needs `make up`, migrations and seed)
	uv run pytest -m integration -o addopts=""

check: lint typecheck test  ## Everything CI runs without services

evals:  ## Agent eval suite with an LLM judge (paid API calls)
	uv run python scripts/run_evals.py --judge openrouter:google/gemini-3.1-flash-lite

image:  ## Build the Docker image locally
	docker build -t voiceagent .
