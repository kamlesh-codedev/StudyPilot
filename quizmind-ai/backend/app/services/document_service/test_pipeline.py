
from pathlib import Path

import fitz
import pytest

from backend.app.services.document_service.chunker import chunk_pages

from backend.app.services.document_service.text_cleaner import clean_pages
from backend.app.services.document_service.pdf_extractor import (
    extract_pdf,
    EmptyPDFError,
    EncryptedPDFError,
)
from backend.app.services.document_service.make_sample_pdf import build_sample_pdf
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

@pytest.fixture
def sample_pdf_path(tmp_path: Path) -> Path:
    pdf_file = tmp_path / "sample.pdf"
    build_sample_pdf(str(pdf_file))
    return pdf_file


def test_end_to_end_pipeline_metadata_and_types(sample_pdf_path: Path) -> None:
    extracted = extract_pdf(sample_pdf_path)
    cleaned = clean_pages(extracted)
    chunks = chunk_pages(cleaned, document_id=1)

    assert len(extracted) >= 1
    assert len(chunks) >= 2

    required_keys = {
        "document_id",
        "page_number",
        "chunk_index",
        "content_type",
        "section_title",
        "content",
    }

    for idx, ch in enumerate(chunks):
        assert required_keys.issubset(ch.keys())
        assert ch["document_id"] == 1
        assert isinstance(ch["page_number"], int)
        assert ch["page_number"] >= 1
        assert ch["chunk_index"] == idx
        assert ch["content_type"] in {"text", "table"}
        assert isinstance(ch["section_title"], str)
        assert ch["section_title"].strip() != ""
        assert isinstance(ch["content"], str)
        assert ch["content"].strip() != ""

    table_chunks = [
        ch for ch in chunks
        if ch["content_type"] == "table"
    ]

    assert len(table_chunks) >= 1
    assert "| ID | Name | Department |" in table_chunks[0]["content"]


def test_cleaner_preserves_sql_and_fixes_hyphenation() -> None:
    mock_pages = [
        {
            "page_number": 2,
            "text": (
                "DBMS Notes - Page 2\n\n"
                "Normalization\n\n"
                "Database normali-\nzation reduces redundancy.\n\n"
                "SELECT student_id, course_code\n"
                "FROM enrollments\n"
                "WHERE grade != 'F';\n\n"
                "2"
            ),
            "tables": [],
        }
    ]

    cleaned = clean_pages(mock_pages)
    text = cleaned[0]["text"]

    assert "normalization" in text

    assert (
        "SELECT student_id, course_code\n"
        "FROM enrollments\n"
        "WHERE grade != 'F';"
    ) in text

    assert "\n2" not in text.strip().splitlines()[-1]


def test_chunker_respects_size_overlap_section_and_table_split() -> None:
    long_paragraph = (
        "Relational schemas enforce integrity constraints. " * 40
    )

    large_table = {
        "headers": ["ColA", "ColB"],
        "rows": [
            [
                f"val_{i}_" + ("x" * 60),
                f"desc_{i}_" + ("y" * 60),
            ]
            for i in range(15)
        ],
        "markdown": "",
    }

    mock_pages = [
        {
            "page_number": 3,
            "headings": ["Section One", "Section Two"],
            "text": (
                f"Section One\n\n{long_paragraph}\n\n"
                "Section Two\n\nShort note."
            ),
            "tables": [large_table],
        }
    ]

    chunks = chunk_pages(
        mock_pages,
        document_id=7,
        max_chars=300,
        overlap_chars=50,
        max_table_chars=450,
    )

    text_chunks = [
        c for c in chunks if c["content_type"] == "text"
    ]

    table_chunks = [
        c for c in chunks if c["content_type"] == "table"
    ]

    assert len(text_chunks) > 1

    assert any(
        c["section_title"] == "Section One"
        for c in text_chunks
    )

    assert any(
        c["section_title"] == "Section Two"
        for c in text_chunks
    )

    assert len(table_chunks) > 1

    for tc in table_chunks:
        assert len(tc["content"]) <= 450
        assert "| ColA | ColB |" in tc["content"]


def test_empty_pdf_raises_error(tmp_path: Path) -> None:
    empty_pdf = tmp_path / "empty.pdf"

    doc = fitz.open()
    doc.new_page()
    doc.save(str(empty_pdf))
    doc.close()

    with pytest.raises(EmptyPDFError):
        extract_pdf(empty_pdf)


def test_encrypted_pdf_raises_error(tmp_path: Path) -> None:
    enc_pdf = tmp_path / "encrypted.pdf"

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Secret notes")

    doc.save(
        str(enc_pdf),
        encryption=fitz.PDF_ENCRYPT_AES_256,
        owner_pw="owner123",
        user_pw="user123",
    )

    doc.close()

    with pytest.raises(EncryptedPDFError):
        extract_pdf(enc_pdf)
