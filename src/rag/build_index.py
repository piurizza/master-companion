"""Build a FAISS index from a game manual PDF.

Usage:
    python -m src.rag.build_index --config config/<game>.yaml
"""

import argparse
from pathlib import Path

from sentence_transformers import SentenceTransformer

from src.llm.config import GameConfig
from src.rag.chunker import build_chunks
from src.rag.pdf_extract import CleanupRules
from src.rag.rosters import build_roster_chunks
from src.rag.store import VectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Build RAG index from a game manual")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default=None, help="Override config.rag_index_path")
    args = parser.parse_args()

    config = GameConfig.from_yaml(args.config)
    manual = Path(config.manual_path)
    if not manual.exists():
        raise SystemExit(f"Manual not found: {manual}")

    output_path = args.output or config.rag_index_path
    if not output_path:
        raise SystemExit("Set rag_index_path in config or pass --output")

    rules = CleanupRules.from_lists(
        skip_pages_before=config.skip_pages_before,
        tail_markers=config.tail_markers,
        strip_patterns=config.strip_patterns,
    )

    print(f"Chunking {manual}...")
    chunks, cleaned_pages = build_chunks(
        manual, size=config.rag_chunk_size, overlap=config.rag_chunk_overlap, rules=rules
    )
    print(f"  {len(chunks)} page chunks")

    if config.synthetic_rosters:
        print("Building synthetic roster chunks...")
        chunks.extend(build_roster_chunks(config.synthetic_rosters, cleaned_pages, config.name))

    print(f"Loading embedding model {config.embedding_model}...")
    model = SentenceTransformer(config.embedding_model)

    print(f"Encoding {len(chunks)} chunks...")
    embeddings = model.encode(
        [c.text for c in chunks],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
        batch_size=32,
    )

    store = VectorStore.build(embeddings, chunks)
    store.save(output_path)
    print(f"Index saved to {output_path}")


if __name__ == "__main__":
    main()
