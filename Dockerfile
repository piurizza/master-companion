FROM python:3.12-slim AS base

WORKDIR /app

# Install build dependencies for llama-cpp-python with CUDA
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    && rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Install dependencies
COPY pyproject.toml .python-version ./
RUN CMAKE_ARGS="-DGGML_CUDA=on" uv sync --no-dev --no-install-project

# Copy application code
COPY src/ src/

EXPOSE 8501

CMD ["uv", "run", "streamlit", "run", "src/app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
