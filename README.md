# Master Companion

Local LLM companion for tabletop RPG game masters. Feed it your game manual, and it helps with rule lookups, NPC creation, and world-building.

## Quick Start

```bash
# Install dependencies
make install

# Download a GGUF model (e.g., Llama 3.1 8B Instruct Q4_K_M)
# Place it in models/ and update config/fabula_ultima.yaml with the filename

# Run locally
make run

# Share via ngrok (set NGROK_AUTHTOKEN in .env)
make share
```

## Game Systems

Game-agnostic framework. Add a new game by creating a YAML config in `config/`:

```yaml
name: "Your Game"
language: "en"
model_path: "models/your-model.gguf"
system_prompt: |
  Your system prompt here...
```

## Fine-Tuning

```bash
# 1. Place your game manual PDF in data/
# 2. Extract training data
make prepare-data GAME=fabula_ultima

# 3. Fill in the 'output' field in the generated JSONL
# 4. Run QLoRA fine-tuning
make fine-tune GAME=fabula_ultima
```

## Docker

```bash
# Requires nvidia-container-toolkit for GPU support
make up    # start
make logs  # follow logs
make down  # stop
```
