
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
    bbox: tuple[float, float, float, float] | None = None


@dataclass
class CleanedPage:
    """Cleaned content for a single page."""

    page_number: int
    text: str
    headings: list[str] = field(default_factory=list)
    tables: list[CleanedTable] = field(default_factory=list)
    elements: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_HYPHEN_WRAP_RE = re.compile(
    r"([A-Za-z]{2,})-\s*\n\s*([a-z]{2,})"
)

_STANDALONE_PAGE_NUM_RE = re.compile(
    r"^\s*(?:page\s*)?\d+(?:\s*(?:/|of)\s*\d+)?\s*$",
    re.IGNORECASE,
)

_NUMBERED_HEADING_RE = re.compile(
    r"^\d+(?:\.\d+)*[.)]?\s+[A-Za-z][A-Za-z0-9\s:_-]{1,80}$"
)

_SQL_PATTERN_RE = re.compile(
    r"(?:\b(?:SELECT|FROM|WHERE|JOIN|INNER JOIN|LEFT JOIN|"
    r"RIGHT JOIN|FULL JOIN|ON|GROUP BY|HAVING|ORDER BY|LIMIT|"
    r"INSERT INTO|VALUES|UPDATE|SET|DELETE FROM|CREATE TABLE|"
    r"ALTER TABLE|DROP TABLE|PRIMARY KEY|FOREIGN KEY|REFERENCES|"
    r"DISTINCT|UNION|AS|AND|OR|NOT|IN|BETWEEN|LIKE|IS NULL|"
    r"IS NOT NULL)\b|;\s*$)",
    re.IGNORECASE,
)

_MATH_PATTERN_RE = re.compile(
    r"(?:[=<>!]=?|≤|≥|≠|∈|∉|∪|∩|⊂|⊆|∀|∃|∑|∏|√|→|⇒|⇔|"
    r"[+\-*/^%]\s*=|\b(?:sum|avg|count|min|max|pi|sigma|theta|rho)\s*\()",
    re.IGNORECASE,
)


def _normalize_inline_spaces(text: str) -> str:
    return re.sub(r"[ \t\f\v]+", " ", text).strip()


def _is_technical_line(line: str) -> bool:
    s = _normalize_inline_spaces(line)

    if not s:
        return False

    if _SQL_PATTERN_RE.search(s):
        return True

    if _MATH_PATTERN_RE.search(s):
        return True

    symbol_count = sum(
        1 for ch in s
        if ch in "=+-*/^%<>(){}[];|&~"
    )

    if len(s) <= 80 and symbol_count >= 2:
        return True

    return False


def _is_technical_block(lines: list[str]) -> bool:
    if not lines:
        return False

    tech_lines = sum(
        1 for line in lines
        if _is_technical_line(line)
    )

    return tech_lines >= 1 and (
        tech_lines / len(lines)
    ) >= 0.4


def _detect_repeated_edge_lines(
    pages: list[dict[str, Any]],
    min_pages: int = 3,
    min_ratio: float = 0.5,
) -> set[str]:

    if len(pages) < min_pages:
        return set()

    edge_counts: Counter[str] = Counter()

    for page in pages:
        raw_text = page.get("text", "") or ""

        lines = [
            _normalize_inline_spaces(line)
            for line in raw_text.splitlines()
            if line.strip()
        ]

        if not lines:
            continue

        candidates = {lines[0]}

        if len(lines) > 1:
            candidates.add(lines[-1])

        for candidate in candidates:

            if (
                len(candidate) > 90
                or _is_technical_line(candidate)
                or _NUMBERED_HEADING_RE.match(candidate)
            ):
                continue

            key = re.sub(
                r"\b\d+\b",
                "#",
                candidate.lower(),
            )

            edge_counts[key] += 1

    threshold = max(
        min_pages,
        int(len(pages) * min_ratio),
    )

    return {
        key
        for key, count in edge_counts.items()
        if count >= threshold
    }


def _is_repeated_edge_line(
    line: str,
    repeated_keys: set[str],
) -> bool:

    cleaned = _normalize_inline_spaces(line)

    if not cleaned:
        return False

    if _STANDALONE_PAGE_NUM_RE.match(cleaned):
        return True

    key = re.sub(
        r"\b\d+\b",
        "#",
        cleaned.lower(),
    )

    return key in repeated_keys


def _looks_like_heading(line: str) -> bool:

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

    if not 1 <= len(words) <= 8:
        return False

    title_like_words = sum(
        1
        for word in words
        if (
            word[:1].isupper()
            or word.isupper()
            or word.lower() in {
                "of", "and", "in", "to",
                "for", "with", "on"
            }
        )
    )

    return title_like_words / len(words) >= 0.75


def _clean_page_text(
    raw_text: str,
    repeated_keys: set[str],
) -> tuple[str, list[str]]:

    if not raw_text.strip():
        return "", []

    text = _HYPHEN_WRAP_RE.sub(
        r"\1\2",
        raw_text,
    )

    filtered_lines: list[str] = []

    for line in text.splitlines():

        if _is_repeated_edge_line(
            line,
            repeated_keys,
        ):
            continue

        filtered_lines.append(
            "" if not line.strip()
            else _normalize_inline_spaces(line)
        )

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

        if _is_technical_block(lines):
            cleaned_blocks.append(
                "\n".join(lines)
            )
            continue

        if (
            len(lines) == 1
            and _looks_like_heading(lines[0])
        ):
            heading = lines[0]

            detected_headings.append(heading)
            cleaned_blocks.append(heading)
            continue

        merged_lines: list[str] = []

        for line in lines:

            if not merged_lines:
                merged_lines.append(line)
                continue

            previous = merged_lines[-1]

            starts_new_list_item = bool(
                re.match(
                    r"^(?:[-*•▪◦]|(?:\d+|[a-zA-Z])[.)])\s+",
                    line,
                )
            )

            previous_ends_block = previous.endswith(
                (":", ";")
            )

            if starts_new_list_item or previous_ends_block:
                merged_lines.append(f"\n{line}")
            else:
                merged_lines.append(f" {line}")

        paragraph = re.sub(
            r"[ \t]+",
            " ",
            "".join(merged_lines),
        ).strip()

        cleaned_blocks.append(paragraph)

    cleaned_text = "\n\n".join(cleaned_blocks)

    return cleaned_text, detected_headings


def _escape_md_cell(value: str) -> str:
    return value.replace("|", r"\|").strip()


def _clean_tables(
    raw_tables: list[dict[str, Any]],
) -> list[CleanedTable]:

    cleaned_tables: list[CleanedTable] = []

    for tab in raw_tables:

        raw_headers = tab.get("headers") or []
        raw_rows = tab.get("rows") or []

        headers = [
            _normalize_inline_spaces(str(h or ""))
            for h in raw_headers
        ]

        rows: list[list[str]] = []

        for row in raw_rows:

            normalized_row = [
                _normalize_inline_spaces(str(cell or ""))
                for cell in (row or [])
            ]

            if any(cell != "" for cell in normalized_row):
                rows.append(normalized_row)

        if not any(headers) and not rows:
            continue

        col_count = max(
            len(headers),
            max((len(row) for row in rows), default=0),
        )

        headers += [""] * (col_count - len(headers))

        rows = [
            row + [""] * (col_count - len(row))
            for row in rows
        ]

        header_line = (
            "| "
            + " | ".join(
                _escape_md_cell(h)
                for h in headers
            )
            + " |"
        )

        divider_line = (
            "| "
            + " | ".join("---" for _ in range(col_count))
            + " |"
        )

        row_lines = [
            "| "
            + " | ".join(
                _escape_md_cell(cell)
                for cell in row
            )
            + " |"
            for row in rows
        ]

        markdown_table = "\n".join(
            [header_line, divider_line, *row_lines]
        )

        raw_bbox = tab.get("bbox")

        bbox = (
            tuple(float(value) for value in raw_bbox)
            if raw_bbox
            else None
        )

        cleaned_tables.append(
            CleanedTable(
                headers=headers,
                rows=rows,
                markdown=markdown_table,
                bbox=bbox,
            )
        )

    return cleaned_tables


def clean_pages(
    extracted_pages: list[dict[str, Any]],
    as_dict: bool = True,
) -> list[dict[str, Any] | CleanedPage]:

    repeated_keys = _detect_repeated_edge_lines(
        extracted_pages
    )

    cleaned_output: list[
        dict[str, Any] | CleanedPage
    ] = []

    for page in extracted_pages:

        page_number = int(page.get("page_number", 0))
        raw_text = page.get("text", "") or ""
        raw_tables = page.get("tables", []) or []
        raw_blocks = page.get("blocks", []) or []

        cleaned_text, headings = _clean_page_text(
            raw_text,
            repeated_keys,
        )

        cleaned_tables = _clean_tables(raw_tables)

        elements: list[dict[str, Any]] = []

        # Preserve text block positions.
        for block in raw_blocks:

            block_text = block.get("text", "") or ""

            if not block_text.strip():
                continue

            block_cleaned, block_headings = _clean_page_text(
                block_text,
                repeated_keys,
            )

            if not block_cleaned.strip():
                continue

            bbox = block.get("bbox") or (0, 0, 0, 0)

            elements.append({
                "type": "text",
                "y": float(bbox[1]),
                "x": float(bbox[0]),
                "content": block_cleaned,
                "headings": block_headings,
            })

        # Preserve table positions.
        for table in cleaned_tables:

            bbox = table.bbox or (
                999999.0,
                999999.0,
                999999.0,
                999999.0,
            )

            elements.append({
                "type": "table",
                "y": float(bbox[1]),
                "x": float(bbox[0]),
                "table": asdict(table),
            })

        # Sort text and tables in reading order.
        elements.sort(
            key=lambda item: (
                item["y"],
                item["x"],
            )
        )

        # Fallback for test data without block positions.
        if not raw_blocks and cleaned_text.strip():

            elements = [{
                "type": "text",
                "y": 0.0,
                "x": 0.0,
                "content": cleaned_text,
                "headings": headings,
            }]

            for table in cleaned_tables:

                elements.append({
                    "type": "table",
                    "y": (
                        float(table.bbox[1])
                        if table.bbox
                        else 999999.0
                    ),
                    "x": (
                        float(table.bbox[0])
                        if table.bbox
                        else 0.0
                    ),
                    "table": asdict(table),
                })

            elements.sort(
                key=lambda item: (
                    item["y"],
                    item["x"],
                )
            )

        cleaned_page = CleanedPage(
            page_number=page_number,
            text=cleaned_text,
            headings=headings,
            tables=cleaned_tables,
            elements=elements,
        )

        cleaned_output.append(
            cleaned_page.to_dict()
            if as_dict
            else cleaned_page
        )

    return cleaned_output
