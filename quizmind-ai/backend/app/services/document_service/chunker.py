from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import re
from typing import Any


@dataclass
class Chunk:
    """Single RAG-ready chunk with full source and structural metadata."""

    document_id: int
    page_number: int
    chunk_index: int
    content_type: str  # "text" or "table"
    section_title: str
    content: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _split_long_unit(unit: str, max_chars: int, overlap_chars: int) -> list[str]:
    """
    Split a single block/paragraph that exceeds `max_chars` along sentence or
    character boundaries with controlled overlap.
    """
    text = unit.strip()
    if len(text) <= max_chars:
        return [text] if text else []

    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue

        if len(sent) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            start = 0
            step = max(1, max_chars - overlap_chars)
            while start < len(sent):
                end = min(len(sent), start + max_chars)
                piece = sent[start:end].strip()
                if piece:
                    chunks.append(piece)
                if end == len(sent):
                    break
                start += step
            continue

        candidate = f"{current} {sent}".strip() if current else sent
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
            if overlap_chars > 0 and current:
                tail = current[-overlap_chars:].strip()
                space_idx = tail.find(" ")
                if 0 < space_idx < len(tail) - 1:
                    tail = tail[space_idx + 1 :]
                next_candidate = f"{tail} {sent}".strip()
                current = next_candidate if len(next_candidate) <= max_chars else sent
            else:
                current = sent

    if current.strip():
        chunks.append(current.strip())

    return chunks


def _pack_text_blocks(
    blocks: list[str],
    max_chars: int,
    overlap_chars: int,
) -> list[str]:
    """
    Pack cleaned text blocks (paragraphs, headings, SQL/math blocks) into chunks
    up to `max_chars` (character-based for MVP; swap for token counts later if needed).
    """
    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for raw_block in blocks:
        block = raw_block.strip()
        if not block:
            continue

        if len(block) > max_chars:
            if current_parts:
                chunks.append("\n\n".join(current_parts))
                current_parts = []
                current_len = 0
            chunks.extend(_split_long_unit(block, max_chars, overlap_chars))
            continue

        separator_len = 2 if current_parts else 0
        if current_len + separator_len + len(block) <= max_chars:
            current_parts.append(block)
            current_len += separator_len + len(block)
        else:
            if current_parts:
                chunks.append("\n\n".join(current_parts))

            if overlap_chars > 0 and current_parts:
                prev_text = "\n\n".join(current_parts)
                overlap_seed = prev_text[-overlap_chars:].strip()
                space_idx = overlap_seed.find(" ")
                if 0 < space_idx < len(overlap_seed) - 1:
                    overlap_seed = overlap_seed[space_idx + 1 :]
                if overlap_seed and len(overlap_seed) + 2 + len(block) <= max_chars:
                    current_parts = [overlap_seed, block]
                    current_len = len(overlap_seed) + 2 + len(block)
                else:
                    current_parts = [block]
                    current_len = len(block)
            else:
                current_parts = [block]
                current_len = len(block)

    if current_parts:
        chunks.append("\n\n".join(current_parts))

    return chunks


def _escape_md_cell(value: str) -> str:
    return value.replace("|", r"\|").strip()


def _format_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    col_count = max(len(headers), max((len(r) for r in rows), default=0), 1)
    norm_headers = (headers + [""] * (col_count - len(headers)))[:col_count]
    norm_rows = [(r + [""] * (col_count - len(r)))[:col_count] for r in rows]

    header_line = "| " + " | ".join(_escape_md_cell(h) for h in norm_headers) + " |"
    divider_line = "| " + " | ".join("---" for _ in range(col_count)) + " |"
    row_lines = [
        "| " + " | ".join(_escape_md_cell(c) for c in row) + " |"
        for row in norm_rows
    ]
    return "\n".join([header_line, divider_line, *row_lines])


def _split_oversized_row(
    headers: list[str],
    row: list[str],
    max_chars: int,
) -> list[str]:
    """
    Split a single oversized row by slicing long cell values across sub-rows while
    keeping table headers intact in every emitted chunk. Raises `ValueError` if
    `max_chars` cannot fit the header plus at least 1 character per cell.
    """
    header_prefix = _format_markdown_table(headers, [])
    num_cols = max(len(headers), len(row), 1)
    min_single_row = _format_markdown_table(headers, [["x"] * num_cols])

    if len(min_single_row) > max_chars:
        raise ValueError(
            f"max_chars ({max_chars}) is too small to fit table headers and a valid "
            f"row of {num_cols} columns (minimum required: {len(min_single_row)} chars)."
        )

    # Account for Markdown row framing ("| " + " | ".join(...) + " |"):
    # outer padding is 4 chars ("| " and " |"), plus 3 chars (" | ") between adjacent cells.
    framing_overhead = 4 + max(0, num_cols - 1) * 3
    # Allow 1 extra newline before the first row when appended to header_prefix.
    available_for_cells = max_chars - len(header_prefix) - 1 - framing_overhead
    max_cell_len = max(1, available_for_cells // num_cols)

    padded_row = (row + [""] * (num_cols - len(row)))[:num_cols]

    def slice_cell_to_width(cell: str, width: int) -> list[str]:
        if len(cell) <= width:
            return [cell]
        parts = [cell[i : i + width] for i in range(0, len(cell), width)]
        return [p for p in parts if p != ""]

    cell_slices: list[list[str]] = [
        slice_cell_to_width(cell, max_cell_len) for cell in padded_row
    ]
    max_parts = max((len(slices) for slices in cell_slices), default=1)

    sub_rows: list[list[str]] = [
        [slices[part_idx] if part_idx < len(slices) else "" for slices in cell_slices]
        for part_idx in range(max_parts)
    ]

    packed_chunks: list[str] = []
    current_sub_rows: list[list[str]] = []

    for sub_row in sub_rows:
        candidate = _format_markdown_table(headers, [*current_sub_rows, sub_row])
        if len(candidate) <= max_chars:
            current_sub_rows.append(sub_row)
            continue

        if current_sub_rows:
            packed_chunks.append(_format_markdown_table(headers, current_sub_rows))
            current_sub_rows = []

        # Re-check with a tighter per-cell budget if a single sub_row still exceeds max_chars
        tight_cell_len = max_cell_len
        fit_sub_rows = [sub_row]
        while len(_format_markdown_table(headers, fit_sub_rows)) > max_chars:
            tight_cell_len //= 2
            if tight_cell_len < 1:
                raise ValueError(
                    f"Unable to split oversized row within max_chars={max_chars} "
                    f"while preserving Markdown table structure."
                )
            re_slices = [slice_cell_to_width(c, tight_cell_len) for c in sub_row]
            re_parts = max(len(s) for s in re_slices)
            fit_sub_rows = [
                [s[idx] if idx < len(s) else "" for s in re_slices]
                for idx in range(re_parts)
            ]

        for r_idx, fitted_row in enumerate(fit_sub_rows):
            test_batch = [*current_sub_rows, fitted_row]
            if len(_format_markdown_table(headers, test_batch)) <= max_chars:
                current_sub_rows = test_batch
            else:
                if current_sub_rows:
                    packed_chunks.append(_format_markdown_table(headers, current_sub_rows))
                current_sub_rows = [fitted_row]

    if current_sub_rows:
        packed_chunks.append(_format_markdown_table(headers, current_sub_rows))

    return packed_chunks


def _chunk_table(table_dict: dict[str, Any], max_chars: int) -> list[str]:
    """
    Convert a cleaned table into one or more Markdown table chunks.
    Repeats the header row when splitting across chunks and splits oversized rows
    so chunks stay within `max_chars`.
    """
    headers = [str(h or "") for h in (table_dict.get("headers") or [])]
    rows = [
        [str(c or "") for c in (r or [])]
        for r in (table_dict.get("rows") or [])
    ]

    preformatted_md = (table_dict.get("markdown") or "").strip()
    if preformatted_md and len(preformatted_md) <= max_chars:
        return [preformatted_md]

    full_md = _format_markdown_table(headers, rows)
    if len(full_md) <= max_chars or not rows:
        return [full_md] if full_md.strip() else []

    table_chunks: list[str] = []
    batch_rows: list[list[str]] = []

    for row in rows:
        candidate_md = _format_markdown_table(headers, [*batch_rows, row])
        if len(candidate_md) <= max_chars:
            batch_rows.append(row)
            continue

        if batch_rows:
            table_chunks.append(_format_markdown_table(headers, batch_rows))
            batch_rows = []

        single_row_md = _format_markdown_table(headers, [row])
        if len(single_row_md) <= max_chars:
            batch_rows = [row]
        else:
            table_chunks.extend(_split_oversized_row(headers, row, max_chars))

    if batch_rows:
        table_chunks.append(_format_markdown_table(headers, batch_rows))

    return [tc for tc in table_chunks if tc.strip()]


def chunk_pages(
    cleaned_pages: list[dict[str, Any]],
    document_id: int,
    max_chars: int = 800,
    overlap_chars: int = 120,
    max_table_chars: int = 1600,
    as_dict: bool = True,
) -> list[dict[str, Any] | Chunk]:
    """
    Create meaningful text and table chunks from `clean_pages` output, attaching
    required metadata (`document_id`, `page_number`, `chunk_index`, `content_type`,
    `section_title`, `content`) to every chunk.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be >= 0 and less than max_chars")

    chunks: list[dict[str, Any] | Chunk] = []
    chunk_index = 0
    current_section = "General"

    for page in cleaned_pages:
        page_number = int(page.get("page_number", 0))
        page_headings = [str(h).strip() for h in (page.get("headings") or []) if str(h).strip()]
        raw_text = page.get("text", "") or ""
        tables = page.get("tables") or []

        text_blocks = [blk.strip() for blk in raw_text.split("\n\n") if blk.strip()]
        heading_set = set(page_headings)

        pending_text_blocks: list[str] = []

        def flush_text_buffer(section_name: str) -> None:
            nonlocal chunk_index
            if not pending_text_blocks:
                return
            packed = _pack_text_blocks(
                pending_text_blocks,
                max_chars=max_chars,
                overlap_chars=overlap_chars,
            )
            pending_text_blocks.clear()
            for piece in packed:
                cleaned_piece = piece.strip()
                if not cleaned_piece:
                    continue
                item = Chunk(
                    document_id=document_id,
                    page_number=page_number,
                    chunk_index=chunk_index,
                    content_type="text",
                    section_title=section_name,
                    content=cleaned_piece,
                )
                chunks.append(item.to_dict() if as_dict else item)
                chunk_index += 1

        for blk in text_blocks:
            if blk in heading_set:
                flush_text_buffer(current_section)
                current_section = blk
                pending_text_blocks.append(blk)
            else:
                pending_text_blocks.append(blk)

        flush_text_buffer(current_section)

        for tab in tables:
            table_pieces = _chunk_table(tab, max_chars=max_table_chars)
            for t_piece in table_pieces:
                cleaned_table = t_piece.strip()
                if not cleaned_table:
                    continue
                item = Chunk(
                    document_id=document_id,
                    page_number=page_number,
                    chunk_index=chunk_index,
                    content_type="table",
                    section_title=current_section,
                    content=cleaned_table,
                )
                chunks.append(item.to_dict() if as_dict else item)
                chunk_index += 1

    return chunks


if __name__ == "__main__":
    import json

    sample_cleaned_pages = [
        {
            "page_number": 5,
            "headings": ["Normalization"],
            "text": (
                "Normalization\n\n"
                "Database normalization is a technique to reduce redundancy.\n\n"
                "SELECT student_id, course_code\n"
                "FROM enrollments\n"
                "WHERE grade != 'F';"
            ),
            "tables": [
                {
                    "headers": ["ID", "Name", "Department"],
                    "rows": [["1", "Arun", "CSE"], ["2", "Bala", "ECE"]],
                    "markdown": "| ID | Name | Department |\n| --- | --- | --- |\n| 1 | Arun | CSE |\n| 2 | Bala | ECE |",
                }
            ],
        }
    ]

    print(json.dumps(chunk_pages(sample_cleaned_pages, document_id=1), indent=2, ensure_ascii=False))