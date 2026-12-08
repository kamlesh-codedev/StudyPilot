from __future__ import annotations

from dataclasses import asdict, dataclass, field
import logging
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


class PDFExtractionError(Exception):
    """Base exception for PDF extraction failures."""


class EncryptedPDFError(PDFExtractionError):
    """Raised when a PDF is encrypted and cannot be read without authentication."""


class EmptyPDFError(PDFExtractionError):
    """Raised when a PDF contains no extractable text (e.g., scanned image-only PDF)."""


@dataclass
class TextBlock:
    """Represents a single text block and its spatial coordinates on a page."""

    text: str
    bbox: tuple[float, float, float, float]  # (x0, y0, x1, y1)
    block_index: int


@dataclass
class ExtractedTable:
    """Represents a table with normalized headers and row cells."""

    headers: list[str]
    rows: list[list[str]]
    bbox: tuple[float, float, float, float] | None = None


@dataclass
class PageExtraction:
    """Structured extraction result for a single PDF page."""

    page_number: int
    text: str
    blocks: list[TextBlock] = field(default_factory=list)
    tables: list[ExtractedTable] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clean_cell(cell: Any) -> str:
    """Normalize cell values from PyMuPDF table extraction."""
    if cell is None:
        return ""
    return " ".join(str(cell).split()).strip()


def _bbox_overlaps(
    block_bbox: tuple[float, float, float, float],
    table_bbox: tuple[float, float, float, float],
    overlap_threshold: float = 0.5,
) -> bool:
    """
    Return True if `block_bbox` overlaps `table_bbox` by at least `overlap_threshold`
    relative to the text block's area.
    """
    bx0, by0, bx1, by1 = block_bbox
    tx0, ty0, tx1, ty1 = table_bbox

    inter_x0 = max(bx0, tx0)
    inter_y0 = max(by0, ty0)
    inter_x1 = min(bx1, tx1)
    inter_y1 = min(by1, ty1)

    inter_w = max(0.0, inter_x1 - inter_x0)
    inter_h = max(0.0, inter_y1 - inter_y0)
    inter_area = inter_w * inter_h

    if inter_area <= 0.0:
        return False

    block_area = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    if block_area <= 0.0:
        return False

    return (inter_area / block_area) >= overlap_threshold


def _extract_page_blocks(
    page: fitz.Page,
    table_bboxes: list[tuple[float, float, float, float]],
) -> tuple[str, list[TextBlock]]:
    """
    Extract text blocks sorted in natural reading order (top-to-bottom, left-to-right),
    excluding blocks that fall inside detected table regions to avoid duplicate content.
    Note: Sorting by (y0, x0) works well for single-column/simple lecture notes but
    can mix columns in multi-column layouts—refine with column clustering later.
    """
    raw_blocks = page.get_text("blocks")
    text_candidates: list[tuple[float, float, float, float, str]] = []

    for b in raw_blocks:
        x0, y0, x1, y1, content, _block_no, block_type = b
        if block_type != 0:
            continue
        cleaned = content.strip()
        if not cleaned:
            continue

        block_bbox = (float(x0), float(y0), float(x1), float(y1))
        if any(_bbox_overlaps(block_bbox, tb) for tb in table_bboxes):
            continue

        text_candidates.append((block_bbox[0], block_bbox[1], block_bbox[2], block_bbox[3], cleaned))

    text_candidates.sort(key=lambda item: (round(item[1], 1), round(item[0], 1)))

    blocks: list[TextBlock] = []
    joined_parts: list[str] = []

    for idx, (x0, y0, x1, y1, cleaned) in enumerate(text_candidates):
        blocks.append(
            TextBlock(
                text=cleaned,
                bbox=(x0, y0, x1, y1),
                block_index=idx,
            )
        )
        joined_parts.append(cleaned)

    full_text = "\n\n".join(joined_parts)
    return full_text, blocks


def _resolve_headers_and_rows(
    tab: Any,
    raw_rows: list[list[Any]],
) -> tuple[list[str], list[list[str]]]:
    """
    Resolve table `headers` and `rows` using PyMuPDF's `header` metadata when available,
    falling back to the first non-empty row otherwise.
    """
    cleaned_rows: list[list[str]] = []
    for r in raw_rows:
        row_cells = [_clean_cell(c) for c in r]
        if any(cell != "" for cell in row_cells):
            cleaned_rows.append(row_cells)

    if not cleaned_rows:
        return [], []

    header_obj = getattr(tab, "header", None)
    detected_names: list[str] | None = None
    is_external_header = False

    if header_obj is not None:
        raw_names = getattr(header_obj, "names", None)
        if raw_names:
            cleaned_names = [_clean_cell(n) for n in raw_names]
            if any(name != "" for name in cleaned_names):
                detected_names = cleaned_names
        is_external_header = bool(getattr(header_obj, "external", False))

    if detected_names is not None:
        max_cols = max(
            len(detected_names),
            max(len(r) for r in cleaned_rows),
        )
        headers = detected_names + [""] * (max_cols - len(detected_names))
        # When `external` is True, PyMuPDF's header sits outside `tab.extract()` body rows,
        # so all `cleaned_rows` are data rows. When `external` is False, row 0 was the header.
        body_source = cleaned_rows if is_external_header else cleaned_rows[1:]
        rows = [r + [""] * (max_cols - len(r)) for r in body_source]
        return headers, rows

    max_cols = max(len(r) for r in cleaned_rows)
    padded_rows = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]
    headers = padded_rows[0]
    body_rows = padded_rows[1:] if len(padded_rows) > 1 else []
    return headers, body_rows


def _extract_page_tables(page: fitz.Page, page_number: int) -> list[ExtractedTable]:
    """
    Extract tables from a page using PyMuPDF's `find_tables()`, logging any extraction errors.
    """
    extracted_tables: list[ExtractedTable] = []

    try:
        finder = page.find_tables()
    except Exception as exc:
        logger.warning("Table detection failed on page %d: %s", page_number, exc)
        return extracted_tables

    for idx, tab in enumerate(finder.tables):
        try:
            raw_rows = tab.extract()
            headers, rows = _resolve_headers_and_rows(tab, raw_rows)
            if not headers and not rows:
                continue

            bbox = tuple(float(v) for v in tab.bbox) if getattr(tab, "bbox", None) else None
            extracted_tables.append(
                ExtractedTable(
                    headers=headers,
                    rows=rows,
                    bbox=bbox,
                )
            )
        except Exception as exc:
            logger.warning(
                "Failed to parse table %d on page %d: %s",
                idx,
                page_number,
                exc,
            )

    return extracted_tables


def _validate_document(doc: fitz.Document, path: Path) -> None:
    """Validate that the PDF is readable, unencrypted, and contains extractable text."""
    if doc.is_encrypted:
        raise EncryptedPDFError(f"PDF is encrypted and requires a password: {path}")

    if len(doc) == 0:
        raise EmptyPDFError(f"PDF contains zero pages: {path}")

    has_text = any(page.get_text("text").strip() for page in doc)
    if not has_text:
        raise EmptyPDFError(
            f"No extractable text found in PDF (likely scanned or image-only): {path}"
        )


def extract_pdf(pdf_path: str | Path, as_dict: bool = True) -> list[dict[str, Any] | PageExtraction]:
    """
    Open a PDF and extract page-wise text, block positions, and tables.

    Args:
        pdf_path: Path to the input PDF file.
        as_dict: If True, returns plain dictionaries matching the conceptual schema
                 (plus `blocks` and `bbox` metadata). If False, returns `PageExtraction` objects.

    Returns:
        A list of per-page structures for every page in the PDF (1-indexed page numbers).
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a file path, got directory: {path}")

    results: list[dict[str, Any] | PageExtraction] = []

    with fitz.open(path) as doc:
        _validate_document(doc, path)

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_number = page_idx + 1

            page_tables = _extract_page_tables(page, page_number)
            table_bboxes = [t.bbox for t in page_tables if t.bbox is not None]
            page_text, page_blocks = _extract_page_blocks(page, table_bboxes)

            page_result = PageExtraction(
                page_number=page_number,
                text=page_text,
                blocks=page_blocks,
                tables=page_tables,
            )
            results.append(page_result.to_dict() if as_dict else page_result)

    return results


if __name__ == "__main__":
    import json
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if len(sys.argv) < 2:
        print("Usage: python pdf_extractor.py <path_to_pdf>")
        sys.exit(1)

    output = extract_pdf(sys.argv[1], as_dict=True)
    print(json.dumps(output, indent=2, ensure_ascii=False))