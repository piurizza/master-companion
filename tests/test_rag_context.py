import re

from src.llm.config import DEFAULT_RAG_INSTRUCTIONS, GameConfig
from src.rag.chunker import Chunk
from src.rag.context import find_page_refs, format_context, merge_chunks
from src.rag.rosters import build_roster_chunks


def test_find_page_refs_uses_configured_pattern() -> None:
    pattern = re.compile(GameConfig.page_ref_pattern, re.IGNORECASE)
    assert find_page_refs("see page 12 and p. 3", pattern) == {11, 2}


def test_merge_chunks_keeps_order_and_drops_duplicates() -> None:
    a, b, c = Chunk("a", 0, 0), Chunk("b", 0, 1), Chunk("c", 1, 0)
    assert merge_chunks([a, b], [b, c]) == [a, b, c]


def test_format_context_labels_pages_and_rosters() -> None:
    out = format_context([Chunk("x", 4, 0), Chunk("y", -1, 0)], "page", "list")
    assert out == "[page 5]\nx\n\n---\n\n[list]\ny"


def test_roster_collects_items_across_pages_with_unique_ids() -> None:
    pages = [(0, "WARRIOR CLASS\nhits things"), (1, "MAGE CLASS\ncasts spells")]
    rosters = [
        {
            "name": "classes",
            "regex": r"(?:^|\n)(\w+) CLASS\n",  # compiled without MULTILINE
            "template": "{game} classes: {items}",
            "per_item_chunk": {"template": "{item}: {content}", "content_window": 12},
        }
    ]
    chunks = build_roster_chunks(rosters, pages, "Game")

    assert [c.text for c in chunks] == [
        "Game classes: Warrior, Mage",
        "Warrior: hits things",
        "Mage: casts spells",
    ]
    assert len({(c.page_idx, c.chunk_idx) for c in chunks}) == len(chunks)


def test_default_instructions_are_game_agnostic() -> None:
    text = DEFAULT_RAG_INSTRUCTIONS.format(game="Some Game", context="CTX")
    assert "Some Game" in text and text.endswith("CTX")
