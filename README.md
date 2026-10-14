# Master Companion

A local LLM companion for tabletop RPG game masters. Point it at your game's manual and ask about rules, NPCs, or world-building. It runs entirely on your machine, and its answers are grounded in the manual rather than in generic fantasy knowledge.

Any game works: each system is a YAML file in `config/`.

## How it answers

Plain retrieval-augmented generation (embed the manual, fetch the top-k chunks) breaks down on the questions game masters ask most. Master Companion adds three things on top:

- **Synthetic roster chunks.** "Which classes are there?" has no single passage that answers it, because the list is scattered across dozens of pages. At index time, a per-game regex collects every item across the manual into one "roster" chunk. It can also emit one chunk per item with the text after that item's heading. List questions then retrieve a complete answer.
- **Page references.** When a question mentions a page ("what does page 112 say about duels?"), every chunk from that page is pulled into the context, alongside the semantic matches.
- **Strict grounding.** The model may answer only from the retrieved excerpts. If they aren't enough, it replies with a fixed "not in the manual" sentence. It must also flag concepts from other games (an elf in a game without elves) instead of playing along.

The pipeline also has a cleanup step for real-world PDFs. It drops front matter, tables of contents, indexes and credits, removes page numbers and repeated lines, and applies per-game regexes for running headers, drop-cap artifacts or purchase watermarks.

Generation uses llama.cpp with a GGUF model on your GPU. Retrieval uses multilingual sentence-transformers embeddings and a FAISS index. The UI is Streamlit.

## Quick start

```bash
make install                          # deps, including the CUDA 12 runtime extra
cp config/game.yaml.example config/my_game.yaml
# put the manual PDF in data/ and a GGUF model in models/, then edit my_game.yaml

make build-index GAME=my_game         # extract, clean, chunk, embed
make run GAME=my_game                 # http://localhost:8501
```

Game configs, manuals, models and indexes are all gitignored. Your copy of a manual stays on your machine.

### GPU

`make run` puts the `nvidia-*-cu12` packages from the `gpu` extra on `LD_LIBRARY_PATH`. They pair with a CUDA 12 build of `llama-cpp-python`, for example:

```bash
CMAKE_ARGS="-DGGML_CUDA=on" uv pip install --force-reinstall --no-cache-dir llama-cpp-python
```

## Configuring a game

Start from [`config/game.yaml.example`](config/game.yaml.example). Every field has a generic English default, so a minimal config is just a name, a language, a system prompt and a model path. For a manual in another language, override `rag_instructions`, `page_ref_pattern` and the labels so the prompt and the page detection match that language.

| Group | Fields |
| --- | --- |
| Model | `model_path`, `n_ctx`, `n_gpu_layers`, `temperature`, `max_tokens` |
| Retrieval | `rag_enabled`, `rag_index_path`, `embedding_model`, `rag_top_k`, `rag_chunk_size`, `rag_chunk_overlap`, `synthetic_rosters` |
| Prompting | `system_prompt`, `rag_instructions`, `page_ref_pattern`, `page_label`, `roster_label` |
| PDF cleanup | `skip_pages_before`, `tail_markers`, `strip_patterns` |

## Sharing with your table

```bash
# .env: AUTH_PASSWORD=... and NGROK_AUTHTOKEN=...
make run GAME=my_game    # the app reads AUTH_PASSWORD from .env
make share               # public ngrok URL; refuses to start without AUTH_PASSWORD
```

`make run` binds to localhost only. `make run-public` binds to all interfaces, and Docker Compose publishes on `127.0.0.1:8501`.

## Development

```bash
make check    # ruff + mypy --strict + pytest
```
