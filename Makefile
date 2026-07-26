.DEFAULT_GOAL := help
SHELL := /bin/bash

BACKEND := backend
FRONTEND := frontend

# Path to the venv interpreter, relative to $(BACKEND) -- every backend recipe
# cd's there first.
ifeq ($(OS),Windows_NT)
	VENV_PY := .venv/Scripts/python.exe
else
	VENV_PY := .venv/bin/python
endif

PY_PATHS := app tests scripts mcp_servers evaluation run.py

.PHONY: help
help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

# ---------------------------------------------------------------- setup
.PHONY: install
install: install-backend install-frontend ## Install everything

.PHONY: install-backend
install-backend: ## Create venv and install backend deps
	cd $(BACKEND) && python -m uv venv --python 3.11
	# `--python` is required. Without it, `python -m uv pip install` resolves to
	# the interpreter running uv (the system Python), not the venv just created.
	cd $(BACKEND) && python -m uv pip install --python $(VENV_PY) -e ".[dev]"

.PHONY: install-frontend
install-frontend: ## Install frontend deps
	cd $(FRONTEND) && npm install

.PHONY: env
env: ## Create .env from the example
	@test -f .env || cp .env.example .env
	@echo ".env ready"

# ------------------------------------------------------------- services
.PHONY: up
up: ## Start Qdrant, Redis, Postgres
	docker compose up -d qdrant redis postgres

.PHONY: up-all
up-all: ## Start the full stack including the backend container
	docker compose up -d

.PHONY: down
down: ## Stop all services
	docker compose down

.PHONY: reset
reset: ## Stop services and DELETE all volumes (destructive)
	docker compose down -v

.PHONY: logs
logs: ## Tail service logs
	docker compose logs -f

# ------------------------------------------------------------- ingestion
.PHONY: ingest
ingest: ## Ingest the corpus (incremental)
	cd $(BACKEND) && $(VENV_PY) -m scripts.ingest_cli

.PHONY: reingest
reingest: ## Rebuild the index from scratch
	cd $(BACKEND) && $(VENV_PY) -m scripts.ingest_cli --recreate

.PHONY: stats
stats: ## Show index stats
	cd $(BACKEND) && $(VENV_PY) -m scripts.ingest_cli --stats

# ------------------------------------------------------------------- run
.PHONY: dev
dev: ## Run the API
	# run.py, not `uvicorn app.main:app`: on Windows the asyncio event-loop
	# policy must be swapped before the loop exists or psycopg (and therefore
	# the Postgres checkpointer) cannot connect.
	cd $(BACKEND) && $(VENV_PY) run.py

.PHONY: ui
ui: ## Run the frontend dev server
	cd $(FRONTEND) && npm run dev

# ------------------------------------------------------------------ eval
.PHONY: eval
eval: ## Full RAGAS evaluation (slow on CPU)
	cd $(BACKEND) && $(VENV_PY) -m evaluation.run_eval

.PHONY: eval-quick
eval-quick: ## Routing/behaviour checks only, no RAGAS scoring
	cd $(BACKEND) && $(VENV_PY) -m evaluation.run_eval --no-ragas

# ----------------------------------------------------------------- checks
.PHONY: test
test: ## Run backend tests (excludes integration)
	cd $(BACKEND) && $(VENV_PY) -m pytest -m "not integration"

.PHONY: test-integration
test-integration: ## Run integration tests (spawns real MCP servers)
	cd $(BACKEND) && $(VENV_PY) -m pytest -m integration -v

.PHONY: cov
cov: ## Run tests with coverage
	cd $(BACKEND) && $(VENV_PY) -m pytest -m "not integration" --cov=app --cov-report=term-missing

.PHONY: lint
lint: ## Lint backend + frontend
	cd $(BACKEND) && $(VENV_PY) -m ruff check $(PY_PATHS)
	cd $(FRONTEND) && npx eslint src --max-warnings=0

.PHONY: fmt
fmt: ## Auto-format and fix
	cd $(BACKEND) && $(VENV_PY) -m ruff format $(PY_PATHS)
	cd $(BACKEND) && $(VENV_PY) -m ruff check --fix $(PY_PATHS)

.PHONY: types
types: ## Type-check backend + frontend
	cd $(BACKEND) && $(VENV_PY) -m mypy app mcp_servers
	cd $(FRONTEND) && npx tsc --noEmit

.PHONY: build
build: ## Production build of the frontend
	cd $(FRONTEND) && npm run build

.PHONY: check
check: lint types test ## Run all checks
