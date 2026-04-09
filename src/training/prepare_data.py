"""Convert a game manual PDF into a fine-tuning dataset.

Usage:
    python -m src.training.prepare_data --config config/fabula_ultima.yaml --output data/dataset.jsonl
"""

import argparse
import json
from pathlib import Path

from PyPDF2 import PdfReader

from src.llm.config import GameConfig


def extract_text(pdf_path: str | Path) -> list[str]:
    """Extract text from a PDF, one string per page."""
    reader = PdfReader(str(pdf_path))
    return [page.extract_text() or "" for page in reader.pages]


def chunk_pages(pages: list[str], chunk_size: int = 2) -> list[str]:
    """Group consecutive pages into chunks for context."""
    chunks = []
    for i in range(0, len(pages), chunk_size):
        text = "\n\n".join(pages[i : i + chunk_size]).strip()
        if text:
            chunks.append(text)
    return chunks


def build_instruction_pairs(chunks: list[str], game_name: str) -> list[dict[str, str]]:
    """Create instruction/response pairs from text chunks.

    This generates a simple format where each chunk becomes a context-based entry.
    For higher quality, manually curate Q&A pairs or use an LLM to generate them.
    """
    pairs = []
    for i, chunk in enumerate(chunks):
        if len(chunk.split()) < 20:
            continue
        pairs.append(
            {
                "instruction": (
                    f"Spiega il seguente contenuto delle regole di {game_name}, "
                    f"riassumendo i punti chiave in modo chiaro e utile per un Game Master."
                ),
                "input": chunk[:2000],  # Truncate very long chunks
                "output": "",  # To be filled manually or via LLM generation
            }
        )
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare fine-tuning dataset from game manual")
    parser.add_argument("--config", required=True, help="Path to game config YAML")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--chunk-size", type=int, default=2, help="Pages per chunk (default: 2)")
    args = parser.parse_args()

    config = GameConfig.from_yaml(args.config)
    if not config.manual_path:
        print(f"No manual_path set in {args.config}")
        return

    manual = Path(config.manual_path)
    if not manual.exists():
        print(f"Manual not found: {manual}")
        return

    print(f"Extracting text from {manual}...")
    pages = extract_text(manual)
    print(f"  {len(pages)} pages extracted")

    chunks = chunk_pages(pages, chunk_size=args.chunk_size)
    print(f"  {len(chunks)} chunks created")

    pairs = build_instruction_pairs(chunks, config.name)
    print(f"  {len(pairs)} instruction pairs generated")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    print(f"Dataset saved to {output}")
    print(
        "NOTE: The 'output' field is empty. Fill it manually or use an LLM "
        "to generate responses before fine-tuning."
    )


if __name__ == "__main__":
    main()
