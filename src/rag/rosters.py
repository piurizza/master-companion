"""Synthetic "roster" chunks: whole-manual lists that plain chunking scatters.

Questions like "which classes are there?" fail with top-k retrieval because the
answer is spread over dozens of pages. A roster regex collects every item across
the manual into one chunk, and optionally one chunk per item with the text that
follows its heading.
"""

import re
from typing import Any

from src.rag.chunker import Chunk


def build_roster_chunks(
    rosters: list[dict[str, Any]],
    cleaned_pages: list[tuple[int, str]],
    game_name: str,
) -> list[Chunk]:
    """Scan the full manual text for each roster regex and emit synthetic chunks."""
    full_text = "\n".join(text for _, text in cleaned_pages)
    out: list[Chunk] = []
    for spec in rosters:
        name = str(spec["name"])
        pattern = re.compile(str(spec["regex"]), re.IGNORECASE)
        template = str(spec["template"])

        seen: dict[str, int] = {}  # item -> end position of first match
        for m in pattern.finditer(full_text):
            cleaned = m.group(1).strip().title()
            if cleaned and cleaned not in seen:
                seen[cleaned] = m.end()
        if not seen:
            print(f"  roster '{name}': no matches, skipping")
            continue

        text = template.format(game=game_name, items=", ".join(seen))
        out.append(Chunk(text=text, page_idx=-1, chunk_idx=len(out)))
        print(f"  roster '{name}': {len(seen)} items")

        per_item = spec.get("per_item_chunk")
        if isinstance(per_item, dict):
            item_template = str(per_item["template"])
            window = int(per_item.get("content_window", 2500))
            for item, pos in seen.items():
                content = full_text[pos : pos + window].strip()
                text = item_template.format(game=game_name, item=item, content=content)
                out.append(Chunk(text=text, page_idx=-1, chunk_idx=len(out)))
            print(f"  roster '{name}': +{len(seen)} per-item chunks")
    return out
