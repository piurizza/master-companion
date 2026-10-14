.PHONY: help install run run-public share build-index up down logs lint type-check test check

GAME ?=
ENV_FILE := $(if $(wildcard .env),--env-file .env,)

# CUDA runtime shipped via pip (nvidia-cuda-runtime-cu12, nvidia-cublas-cu12, nvidia-cuda-nvrtc-cu12)
NVIDIA_LIBS := .venv/lib/python3.12/site-packages/nvidia
export LD_LIBRARY_PATH := $(NVIDIA_LIBS)/cuda_runtime/lib:$(NVIDIA_LIBS)/cublas/lib:$(NVIDIA_LIBS)/cuda_nvrtc/lib:$(LD_LIBRARY_PATH)

help: ## Show this help message
	@grep -E '^[a-zA-Z_0-9-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install dependencies
	uv sync --all-extras

run: ## Launch Streamlit chat UI on localhost only (GAME= to filter)
	MC_GAME=$(GAME) uv run $(ENV_FILE) streamlit run src/app.py --server.port=8501 --server.address=localhost

run-public: ## Launch Streamlit on all interfaces (GAME= to filter)
	MC_GAME=$(GAME) uv run $(ENV_FILE) streamlit run src/app.py --server.port=8501 --server.headless=true

share: ## Expose Streamlit via ngrok
	uv run --env-file .env python -m src.share

build-index: ## Build RAG index from a manual (GAME=<config name>)
	@test -n "$(GAME)" || { echo "Usage: make build-index GAME=<config name>"; exit 1; }
	uv run python -m src.rag.build_index --config config/$(GAME).yaml

up: ## Start Docker Compose
	docker compose up -d --build

down: ## Stop Docker Compose
	docker compose down

logs: ## Follow Docker logs
	docker compose logs -f

lint: ## Run ruff linter
	uv run ruff check src/ tests/

type-check: ## Run mypy type checker
	uv run mypy src/ tests/

test: ## Run tests
	uv run pytest

check: lint type-check test ## Run all checks
