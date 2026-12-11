from __future__ import annotations

import logging
import os

from sqlalchemy import delete, select

from app.core.database import get_session_factory
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.topic import Topic
from app.services.document_service.chunker import chunk_pages
from app.services.document_service.pdf_extractor import extract_pdf
from app.services.document_service.storage import get_document_path
from app.services.document_service.text_cleaner import clean_pages
from app.services.llm.llm_client import create_gemini_json_caller
from app.services.quiz_service.topic_analyzer import TopicAnalyzer
from app.services.rag.embedding_service import (
    EmbeddingService,
    GeminiEmbeddingProvider,
)

logger = logging.getLogger(__name__)


def process_document(document_id: int, storage_key: str) -> None:
    """Extract, chunk, embed, and analyze a PDF, persisting a single ready state."""
    session = get_session_factory()()
    try:
        document = session.scalar(
            select(Document)
            .where(Document.id == document_id)
            .with_for_update()
        )
        if document is None:
            raise LookupError(f"Document {document_id} no longer exists.")
        if document.status in {"processing", "ready"}:
            return

        document.status = "processing"
        document.error_message = None
        session.commit()

        pdf_path = get_document_path(storage_key)
        extracted_pages = extract_pdf(pdf_path)
        cleaned_pages = clean_pages(extracted_pages)
        chunks = chunk_pages(cleaned_pages, document_id=document_id)
        if not chunks:
            raise ValueError("The PDF produced no usable text chunks.")

        embedding_model = os.getenv(
            "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
        )
        embedding_service = EmbeddingService(
            provider=GeminiEmbeddingProvider(
                model_name=embedding_model,
                dimensions=768,
            )
        )
        embedded_chunks = embedding_service.embed_chunks(chunks)
        if not embedded_chunks:
            raise ValueError("The PDF chunks could not be embedded.")

        analysis = TopicAnalyzer(
            llm_caller=create_gemini_json_caller()
        ).analyze(document_id=document_id, chunks=chunks)
        topics = analysis.get("topics")
        if not isinstance(topics, list) or not topics:
            raise ValueError("No study topics could be identified in this PDF.")

        valid_chunk_indices = {
            int(chunk["chunk_index"]) for chunk in chunks
        }
        persisted_topics: list[Topic] = []
        seen_topic_names: set[str] = set()
        for item in topics:
            name = str(item.get("topic_name") or "").strip()[:255]
            normalized_name = name.casefold()
            if not name or normalized_name in seen_topic_names:
                continue
            indices_set: set[int] = set()
            raw_indices = item.get("chunk_indices")
            if isinstance(raw_indices, list):
                for raw_index in raw_indices:
                    if isinstance(raw_index, bool):
                        continue
                    try:
                        chunk_index = int(raw_index)
                    except (TypeError, ValueError):
                        continue
                    if chunk_index in valid_chunk_indices:
                        indices_set.add(chunk_index)
            indices = sorted(indices_set)
            if not indices:
                continue
            seen_topic_names.add(normalized_name)
            persisted_topics.append(
                Topic(
                    document_id=document_id,
                    name=name,
                    description=str(item.get("description") or "").strip() or None,
                    source_chunk_indices=indices,
                )
            )
        if not persisted_topics:
            raise ValueError("No study topics had valid source chunks.")

        session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        session.execute(delete(Topic).where(Topic.document_id == document_id))
        for item in embedded_chunks:
            chunk = item if isinstance(item, dict) else item.to_dict()
            session.add(
                DocumentChunk(
                    id=f"doc_{document_id}_chunk_{int(chunk['chunk_index'])}",
                    document_id=document_id,
                    page_number=int(chunk["page_number"]),
                    chunk_index=int(chunk["chunk_index"]),
                    content_type=str(chunk["content_type"]),
                    section_title=str(chunk["section_title"])[:255],
                    content=str(chunk["content"]),
                    embedding_model=str(chunk["embedding_model"]),
                    embedding=chunk["embedding"],
                )
            )
        session.add_all(persisted_topics)
        document.status = "ready"
        document.error_message = None
        session.commit()
        logger.info(
            "Processed document %s: %d chunks and %d topics",
            document_id,
            len(embedded_chunks),
            len(persisted_topics),
        )
    except Exception:
        session.rollback()
        logger.exception("Document processing failed for document %s", document_id)
        document = session.get(Document, document_id)
        if document is not None:
            document.status = "failed"
            document.error_message = (
                "Document processing failed. Check backend logs for details."
            )
            session.commit()
        raise
    finally:
        session.close()
