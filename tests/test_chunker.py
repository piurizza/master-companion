from src.rag.chunker import chunk_text


def test_packs_paragraphs_up_to_size() -> None:
    text = "aaaa\nbbbb\ncccc"
    assert chunk_text(text, size=9, overlap=0) == ["aaaa\nbbbb", "cccc"]


def test_overlap_carries_tail_into_next_chunk() -> None:
    chunks = chunk_text("aaaa\nbbbb", size=4, overlap=2)
    assert chunks == ["aaaa", "aa\nbbbb"]


def test_blank_text_yields_no_chunks() -> None:
    assert chunk_text(" \n\n ", size=100, overlap=10) == []
