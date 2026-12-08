from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import re
from typing import Any


@dataclass
class CleanedTable:
    """Normalized table structure ready for chunking."""

    headers: list[str]
    rows: list[list[str]]
    markdown: str


@dataclass
class CleanedPage:
    """Cleaned content for a single page while preserving structural cues."""

    page_number: int
    text: str
    headings: list[str] = field(default_factory=list)
    tables: list[CleanedTable] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Hyphenation across line breaks: e.g., "normali-\nzation" -> "normalization"
_HYPHEN_WRAP_RE = re.compile(r"([A-Za-z]{2,})-\s*\n\s*([a-z]{2,})")

# Standalone page numbers or "Page 3 of 10" lines
_STANDALONE_PAGE_NUM_RE = re.compile(
    r"^\s*(?:page\s*)?\d+(?:\s*(?:/|of)\s*\d+)?\s*$",
    re.IGNORECASE,
)

# Numbered section headings like "2.1 Normalization"
_NUMBERED_HEADING_RE = re.compile(r"^\d+(?:\.\d+)*[.)]?\s+[A-Za-z][A-Za-z0-9\s:_-]{1,80}$")

# SQL keywords and clause starters
_SQL_PATTERN_RE = re.compile(
    r"(?:\b(?:SELECT|FROM|WHERE|JOIN|INNER JOIN|LEFT JOIN|RIGHT JOIN|FULL JOIN|ON|GROUP BY|HAVING|ORDER BY|LIMIT|INSERT INTO|VALUES|UPDATE|SET|DELETE FROM|CREATE TABLE|ALTER TABLE|DROP TABLE|PRIMARY KEY|FOREIGN KEY|REFERENCES|DISTINCT|UNION|AS|AND|OR|NOT|IN|BETWEEN|LIKE|IS NULL|IS NOT NULL)\b|;\s*$)",
    re.IGNORECASE,
)

# Mathematical symbols, relational operators, and equation lines
_MATH_PATTERN_RE = re.compile(
    r"(?:[=<>!]=?|≤|≥|≠|∈|∉|∪|∩|⊂|⊆|∀|∃|∑|∏|√|→|⇒|⇔|[+\-*/^%]\s*=|\b(?:sum|avg|count|min|max|pi|sigma|theta|rho)\s*\()",
    re.IGNORECASE,
)


def _normalize_inline_spaces(text: str) -> str:
    """Collapse repeated horizontal spaces/tabs without altering symbols or operators."""
    return re.sub(r"[ \t\f\v]+", " ", text).strip()


def _is_technical_line(line: str) -> bool:
    """Detect whether a single line looks like SQL, code, or a mathematical expression."""
    s = _normalize_inline_spaces(line)
    if not s:
        return False
    if _SQL_PATTERN_RE.search(s):
        return True
    if _MATH_PATTERN_RE.search(s):
        return True
    # High symbol density relative to length often indicates formulas or expressions
    symbol_count = sum(1 for ch in s if ch in "=+-*/^%<>(){}[];|&~")
    if len(s) <= 80 and symbol_count >= 2:
        return True
    return False


def _is_technical_block(lines: list[str]) -> bool:
    """Detect whether a group of lines represents a technical/SQL/math block."""
    if not lines:
        return False
    tech_lines = sum(1 for ln in lines if _is_technical_line(ln))
    return tech_lines >= 1 and (tech_lines / len(lines)) >= 0.4


def _detect_repeated_edge_lines(
    pages: list[dict[str, Any]],
    min_pages: int = 3,
    min_ratio: float = 0.5,
) -> set[str]:
    """
    Identify likely running headers or footers by checking the first and last
    non-empty lines across multiple pages (requires at least `min_pages`).
    """
    if len(pages) < min_pages:
        return set()

    edge_counts: Counter[str] = Counter()

    for page in pages:
        raw_text = page.get("text", "") or ""
        lines = [_normalize_inline_spaces(ln) for ln in raw_text.splitlines() if ln.strip()]
        if not lines:
            continue

        candidates = {lines[0]}
        if len(lines) > 1:
            candidates.add(lines[-1])

        for cand in candidates:
            if len(cand) > 90 or _is_technical_line(cand) or _NUMBERED_HEADING_RE.match(cand):
                continue
            normalized_key = re.sub(r"\b\d+\b", "#", cand.lower())
            edge_counts[normalized_key] += 1

    threshold = max(min_pages, int(len(pages) * min_ratio))
    return {key for key, count in edge_counts.items() if count >= threshold}


def _is_repeated_edge_line(line: str, repeated_keys: set[str]) -> bool:
    """Check whether a line matches a detected running header/footer or standalone page number."""
    cleaned = _normalize_inline_spaces(line)
    if not cleaned:
        return False
    if _STANDALONE_PAGE_NUM_RE.match(cleaned):
        return True
    key = re.sub(r"\b\d+\b", "#", cleaned.lower())
    return key in repeated_keys


def _looks_like_heading(line: str) -> bool:
    """
    Heuristic heading detector (best-effort only; not guaranteed).
    Avoids classifying SQL/math or full punctuated sentences as headings.
    """
    s = _normalize_inline_spaces(line)
    if not s or len(s) > 90:
        return False
    if s.endswith((".", ";", ",", "?", "!")):
        return False
    if _is_technical_line(s):
        return False
    if _NUMBERED_HEADING_RE.match(s):
        return True

    words = s.split()
    if 1 <= len(words) <= 8:
        title_like_words = sum(
            1
            for w in words
            if w[:1].isupper()
            or w.isupper()
            or w.lower() in {"of", "and", "in", "to", "for", "with", "on"}
        )
        return title_like_words / len(words) >= 0.75

    return False


def _clean_page_text(raw_text: str, repeated_keys: set[str]) -> tuple[str, list[str]]:
    """
    Clean page text:
    - Remove repeated headers/footers and standalone page numbers
    - Fix hyphenated word breaks across lines
    - Preserve line breaks in SQL and mathematical/technical blocks
    - Join wrapped prose lines while keeping headings, list items, and paragraph breaks
    """
    if not raw_text.strip():
        return "", []

    # 1. Repair hyphenated line wraps across lines
    text = _HYPHEN_WRAP_RE.sub(r"\1\2", raw_text)

    # 2. Filter repeated headers/footers and split into blank-line-separated groups
    filtered_lines: list[str] = []
    for line in text.splitlines():
        if _is_repeated_edge_line(line, repeated_keys):
            continue
        filtered_lines.append("" if not line.strip() else _normalize_inline_spaces(line))

    raw_paragraphs: list[list[str]] = []
    current_group: list[str] = []
    for item in filtered_lines:
        if item == "":
            if current_group:
                raw_paragraphs.append(current_group)
                current_group = []
        else:
            current_group.append(item)
    if current_group:
        raw_paragraphs.append(current_group)

    cleaned_blocks: list[str] = []
    detected_headings: list[str] = []

    for lines in raw_paragraphs:
        if not lines:
            continue

        # Keep SQL / math / technical blocks with original line breaks intact
        if _is_technical_block(lines):
            cleaned_blocks.append("\n".join(lines))
            continue

        # Heuristic single-line heading check
        if len(lines) == 1 and _looks_like_heading(lines[0]):
            heading = lines[0]
            detected_headings.append(heading)
            cleaned_blocks.append(heading)
            continue

        # Prose / list paragraph: join wrapped prose lines while respecting list markers
        merged_lines: list[str] = []
        for ln in lines:
            if not merged_lines:
                merged_lines.append(ln)
                continue

            prev = merged_lines[-1]
            starts_new_list_item = bool(re.match(r"^(?:[-*•▪◦]|(?:\d+|[a-zA-Z])[.)])\s+", ln))
            prev_ends_block = prev.endswith((":", ";"))

            if starts_new_list_item or prev_ends_block:
                merged_lines.append(f"\n{ln}")
            else:
                merged_lines.append(f" {ln}")

        paragraph_str = re.sub(r"[ \t]+", " ", "".join(merged_lines)).strip()
        cleaned_blocks.append(paragraph_str)

    cleaned_text = "\n\n".join(cleaned_blocks)
    return cleaned_text, detected_headings


def _escape_md_cell(value: str) -> str:
    """Escape pipe characters inside a table cell without altering content."""
    return value.replace("|", r"\|").strip()


def _clean_tables(raw_tables: list[dict[str, Any]]) -> list[CleanedTable]:
    """Normalize extracted tables while preserving rows and columns."""
    cleaned_tables: list[CleanedTable] = []

    for tab in raw_tables:
        raw_headers = tab.get("headers") or []
        raw_rows = tab.get("rows") or []

        headers = [_normalize_inline_spaces(str(h or "")) for h in raw_headers]
        rows: list[list[str]] = []

        for r in raw_rows:
            norm_row = [_normalize_inline_spaces(str(c or "")) for c in (r or [])]
            if any(cell != "" for cell in norm_row):
                rows.append(norm_row)

        if not any(h != "" for h in headers) and not rows:
            continue

        col_count = max(
            len(headers),
            max((len(r) for r in rows), default=0),
        )
        headers = headers + [""] * (col_count - len(headers))
        rows = [r + [""] * (col_count - len(r)) for r in rows]

        header_line = "| " + " | ".join(_escape_md_cell(h) for h in headers) + " |"
        divider_line = "| " + " | ".join("---" for _ in range(col_count)) + " |"
        row_lines = [
            "| " + " | ".join(_escape_md_cell(cell) for cell in row) + " |"
            for row in rows
        ]
        markdown_table = "\n".join([header_line, divider_line, *row_lines])

        cleaned_tables.append(
            CleanedTable(
                headers=headers,
                rows=rows,
                markdown=markdown_table,
            )
        )

    return cleaned_tables


def clean_pages(
    extracted_pages: list[dict[str, Any]],
    as_dict: bool = True,
) -> list[dict[str, Any] | CleanedPage]:
    """Clean page-wise extraction results from `pdf_extractor.py` while preserving structure."""
    repeated_keys = _detect_repeated_edge_lines(extracted_pages)
    cleaned_output: list[dict[str, Any] | CleanedPage] = []

    for page in extracted_pages:
        page_number = int(page.get("page_number", 0))
        raw_text = page.get("text", "") or ""
        raw_tables = page.get("tables", []) or []

        cleaned_text, headings = _clean_page_text(raw_text, repeated_keys)
        cleaned_tables = _clean_tables(raw_tables)

        cleaned_page = CleanedPage(
            page_number=page_number,
            text=cleaned_text,
            headings=headings,
            tables=cleaned_tables,
        )
        cleaned_output.append(cleaned_page.to_dict() if as_dict else cleaned_page)

    return cleaned_output