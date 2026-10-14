"""Chunk cleaned manual pages into retrievable passages."""

from dataclasses import dataclass
from pathlib import Path

from src.rag.pdf_extract import CleanupRules, extract_and_clean


@dataclass
class Chunk:
    text: str
    page_idx: int
    chunk_idx: int


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Pack paragraphs into ~size-char chunks with a char-level tail overlap."""
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    if not paragraphs:
        return []

    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if not current:
            current = para
            continue
        if len(current) + len(para) + 1 <= size:
            current = f"{current}\n{para}"
        else:
            chunks.append(current)
            tail = current[-overlap:] if overlap > 0 else ""
            current = f"{tail}\n{para}" if tail else para
    if current:
        chunks.append(current)
    return chunks


def build_chunks(
    pdf_path: str | Path,
    size: int = 600,
    overlap: int = 100,
    rules: CleanupRules | None = None,
) -> tuple[list[Chunk], list[tuple[int, str]]]:
    """Extract, clean, and chunk a manual PDF.

    Returns (chunks, cleaned_pages) so callers can do whole-manual scans
    (e.g. roster extraction) without re-parsing the PDF.
    """
    pages = extract_and_clean(pdf_path, rules)
    out: list[Chunk] = []
    for page_idx, text in pages:
        for chunk_idx, chunk in enumerate(chunk_text(text, size, overlap)):
            out.append(Chunk(text=chunk, page_idx=page_idx, chunk_idx=chunk_idx))
    return out, pages
