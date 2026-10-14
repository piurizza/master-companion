"""Assemble retrieved chunks into the context block handed to the LLM."""

import re

from src.rag.chunker import Chunk


def find_page_refs(text: str, pattern: re.Pattern[str]) -> set[int]:
    """Return 0-based page indices for every explicit page reference in text."""
    return {int(m.group(1)) - 1 for m in pattern.finditer(text)}


def merge_chunks(*groups: list[Chunk]) -> list[Chunk]:
    """Concatenate chunk groups in order, dropping duplicates."""
    seen: set[tuple[int, int]] = set()
    merged: list[Chunk] = []
    for group in groups:
        for c in group:
            key = (c.page_idx, c.chunk_idx)
            if key not in seen:
                seen.add(key)
                merged.append(c)
    return merged


def format_context(chunks: list[Chunk], page_label: str, roster_label: str) -> str:
    """Render chunks as labelled blocks; synthetic roster chunks have page_idx < 0."""
    blocks = [
        f"[{roster_label if c.page_idx < 0 else f'{page_label} {c.page_idx + 1}'}]\n{c.text}"
        for c in chunks
    ]
    return "\n\n---\n\n".join(blocks)
