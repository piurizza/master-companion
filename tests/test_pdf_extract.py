from src.rag.pdf_extract import CleanupRules, clean_text, skip_page

WORDS = " ".join(["word"] * 60)


def test_generic_cleanup_drops_page_numbers_and_repeated_lines() -> None:
    raw = "Title\nTitle\n42\nBody line\n"
    assert clean_text(raw, CleanupRules()) == "Title\nBody line"


def test_strip_patterns_remove_manual_specific_artifacts() -> None:
    rules = CleanupRules.from_lists(strip_patterns=[r"^CHAPTER \d+\s*$", r"Licensed to .* - \d+"])
    raw = "CHAPTER 3\nRules text Licensed to Someone - 123456\n"
    assert clean_text(raw, rules) == "Rules text"


def test_skips_front_matter_short_pages_and_tail_markers() -> None:
    rules = CleanupRules.from_lists(skip_pages_before=2, tail_markers=["CREDITS"])
    assert skip_page(1, WORDS, rules)
    assert not skip_page(2, WORDS, rules)
    assert skip_page(5, "too short", rules)
    assert skip_page(5, f"{WORDS} CREDITS", rules)


def test_skips_table_of_contents() -> None:
    toc = "\n".join(f"Section {i} ....... {i}" for i in range(10)) + f"\n{WORDS}"
    assert skip_page(10, toc, CleanupRules())
