"""Extract and clean text from a game manual PDF."""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from PyPDF2 import PdfReader

_PAGE_NUM_RE = re.compile(r"^\d{1,3}\s*$", re.MULTILINE)
_TOC_DOTS_RE = re.compile(r"\.{3,}")
_INDEX_LINE_RE = re.compile(r",\s*\d{1,3}\s*$", re.MULTILINE)
_MIN_WORDS = 50


@dataclass(frozen=True)
class CleanupRules:
    """Manual-specific cleanup; generic cleanup always applies on top."""

    skip_pages_before: int = 0
    tail_markers: tuple[str, ...] = ()
    strip_patterns: tuple[re.Pattern[str], ...] = ()

    @classmethod
    def from_lists(
        cls,
        skip_pages_before: int = 0,
        tail_markers: Iterable[str] = (),
        strip_patterns: Iterable[str] = (),
    ) -> "CleanupRules":
        return cls(
            skip_pages_before=skip_pages_before,
            tail_markers=tuple(tail_markers),
            strip_patterns=tuple(re.compile(p, re.MULTILINE) for p in strip_patterns),
        )


def clean_text(raw: str, rules: CleanupRules) -> str:
    """Remove PDF extraction artifacts from a page's text."""
    text = raw
    for pattern in rules.strip_patterns:
        text = pattern.sub("", text)
    text = _PAGE_NUM_RE.sub("", text)

    deduped: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        if deduped and stripped == deduped[-1]:
            continue
        deduped.append(stripped)
    return "\n".join(deduped)


def skip_page(page_idx: int, cleaned: str, rules: CleanupRules) -> bool:
    """Decide whether to skip a page entirely (front matter, TOC, index, credits)."""
    if page_idx < rules.skip_pages_before:
        return True
    if len(cleaned.split()) < _MIN_WORDS:
        return True
    if len(_TOC_DOTS_RE.findall(cleaned)) > 5:
        return True
    if len(_INDEX_LINE_RE.findall(cleaned)) > 5:
        return True
    return any(marker in cleaned for marker in rules.tail_markers)


def extract_and_clean(
    pdf_path: str | Path, rules: CleanupRules | None = None
) -> list[tuple[int, str]]:
    """Extract text from PDF, clean it, and filter useless pages.

    Returns list of (page_index, cleaned_text) tuples.
    """
    rules = rules or CleanupRules()
    reader = PdfReader(str(pdf_path))
    pages: list[tuple[int, str]] = []
    for i, page in enumerate(reader.pages):
        cleaned = clean_text(page.extract_text() or "", rules)
        if not skip_page(i, cleaned, rules):
            pages.append((i, cleaned))
    return pages
