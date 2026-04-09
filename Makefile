.PHONY: help install run share prepare-data fine-tune up down logs lint type-check

GAME ?= fabula_ultima

help: ## Show this help message
	@grep -E '^[a-zA-Z_0-9-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install dependencies
	uv sync --all-extras

run: ## Launch Streamlit chat UI locally
	uv run streamlit run src/app.py --server.port=8501 --server.headless=true

share: ## Expose Streamlit via ngrok
	uv run --env-file .env python -m src.share

prepare-data: ## Extract manual PDF into fine-tuning dataset (GAME=fabula_ultima)
	uv run python -m src.training.prepare_data --config config/$(GAME).yaml --output data/$(GAME)_dataset.jsonl

fine-tune: ## Run QLoRA fine-tuning (GAME=fabula_ultima)
	uv run python -m src.training.fine_tune --dataset data/$(GAME)_dataset.jsonl --output models/$(GAME)-lora

up: ## Start Docker Compose
	docker compose up -d --build

down: ## Stop Docker Compose
	docker compose down

logs: ## Follow Docker logs
	docker compose logs -f

lint: ## Run ruff linter
	uv run ruff check src/

type-check: ## Run mypy type checker
	uv run mypy src/
