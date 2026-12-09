from __future__ import annotations
import os
from pathlib import Path
import sys

RAG_DIR = Path(__file__).resolve().parent
SERVICES_DIR = RAG_DIR.parent

sys.path.insert(0, str(SERVICES_DIR))
sys.path.insert(0, str(RAG_DIR))

from document_service.chunker import chunk_pages
from context_builder import ContextBuilder
from embedding_service import EmbeddingService, GeminiEmbeddingProvider
from document_service.pdf_extractor import extract_pdf
from retriever import Retriever
from document_service.text_cleaner import clean_pages
from vector_store import PgVectorStore

from dotenv import load_dotenv
load_dotenv()

PDF_FILE = RAG_DIR.parent / "DBMS_Study_Material_for_StudyPilot.pdf"
DOCUMENT_ID =101
EMBEDDING_MODEL = "gemini-embedding-001"
DIMENSIONS = 768


def main() -> None:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL is not set. Set it before running this test.")

    pdf_path = Path(PDF_FILE)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at: {pdf_path.resolve()}")

    # 1. Extract, clean, and chunk your notes PDF
    extracted = extract_pdf(pdf_path)
    cleaned = clean_pages(extracted)
    chunks = chunk_pages(cleaned, document_id=DOCUMENT_ID, max_chars=800, overlap_chars=120)
    if not chunks:
        raise RuntimeError("No chunks extracted from the PDF.")
    print(f"Extracted {len(extracted)} pages -> created {len(chunks)} chunks.")

    # 2. Embed chunks using Gemini free-tier embeddings
    provider = GeminiEmbeddingProvider(
        model_name=EMBEDDING_MODEL,
        dimensions=DIMENSIONS,
    )
    embed_service = EmbeddingService(
        provider=provider,
        batch_size=16,
        max_retries=3,
        base_delay_seconds=40,
        include_metadata_context=True,
    )
    embedded_chunks = embed_service.embed_chunks(chunks)
    if not embedded_chunks:
        raise RuntimeError("No embeddings were generated.")

    if len(embedded_chunks) != len(chunks):
        raise RuntimeError("Embedding count does not match chunk count.")

    embedding_dim = len(embedded_chunks[0]["embedding"])

    if embedding_dim != DIMENSIONS:
        raise RuntimeError(
            f"Expected {DIMENSIONS} dimensions, got {embedding_dim}."
        )
    print(
        f"Embedded {len(embedded_chunks)} chunks "
        f"(dim={embedding_dim})."
    )

    # 3. Store in PostgreSQL + pgvector (creates extension & table automatically)
    store = PgVectorStore(
        dsn=database_url,
        dimensions=DIMENSIONS,
        embedding_model=EMBEDDING_MODEL,
        table_name="document_chunks_e2e_test",
        use_hnsw=False,
    )
    upserted = store.upsert(embedded_chunks)
    print(f"Upserted {upserted} chunks into PostgreSQL. Total for doc {DOCUMENT_ID}: {store.count(DOCUMENT_ID)}")

    # 4. Retrieve for a study question & quiz verification
    retriever = Retriever(
        embedding_service=embed_service,
        vector_store=store,
        default_top_k=4,
    )
    #test_query = "What are the key concepts and definitions covered in these notes?"

    
    #test_query = "Explain the difference between WHERE and HAVING clauses in SQL."
    test_query = "What is the difference between INNER JOIN and LEFT JOIN in SQL?"
    hits = retriever.retrieve(query=test_query, top_k=4, document_id=DOCUMENT_ID)
    print(f"Retrieved {len(hits)} hits:")
    for i, hit in enumerate(hits, start=1):
        print(
            f"  [{i}] score={hit.score:.4f} | p.{hit.page_number} | "
            f"chunk={hit.chunk_index} | type={hit.content_type} | section={hit.section_title}"
        )

    quiz_hits = retriever.retrieve_for_quiz_verification(
        question_or_claim=test_query,
        document_id=DOCUMENT_ID,
        prefer_tables_first=False,
        top_k=4,
    )

    # 5. Build bounded context with citations
    builder = ContextBuilder(max_context_chars=4000, include_scores=True)
    rag_context = builder.build_context(hits=hits, query=test_query)
    verify_context = builder.build_quiz_verification_context(
        claim_or_question=test_query,
        hits=quiz_hits,
    )

    print("\n--- BUILT RAG CONTEXT ---")
    print(rag_context.context_text)
    print(f"\nCitations: {len(rag_context.citations)} | Dropped: {rag_context.dropped_hits_count}")

    print("\n--- BUILT QUIZ VERIFICATION CONTEXT ---")
    print(verify_context.context_text[:1000])


if __name__ == "__main__":
    main()