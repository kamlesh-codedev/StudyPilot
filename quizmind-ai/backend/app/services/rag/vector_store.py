from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any


class VectorStoreError(Exception):
    """Base exception for vector store operations."""


class VectorDimensionError(VectorStoreError):
    """Raised when a vector dimension does not match the store's expected dimension."""


class EmbeddingModelMismatchError(VectorStoreError):
    """Raised when an incoming embedding uses a different model than the store expects."""


class SchemaCompatibilityError(VectorStoreError):
    """Raised when an existing database schema does not match store configuration."""


_VALID_TABLE_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,62}$")
_REQUIRED_PG_COLUMNS = {
    "id",
    "document_id",
    "page_number",
    "chunk_index",
    "content_type",
    "section_title",
    "content",
    "embedding_model",
    "embedding",
}


@dataclass
class SearchHit:
    """Single similarity search result with chunk text, metadata, and score."""

    id: str
    score: float
    document_id: int
    page_number: int
    chunk_index: int
    content_type: str
    section_title: str
    content: str
    embedding_model: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "score": self.score,
            "document_id": self.document_id,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "content_type": self.content_type,
            "section_title": self.section_title,
            "content": self.content,
            "embedding_model": self.embedding_model,
        }


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(vec_a) != len(vec_b):
        raise VectorDimensionError(
            f"Cannot compute similarity for mismatched vector lengths: {len(vec_a)} vs {len(vec_b)}."
        )

    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0

    for a, b in zip(vec_a, vec_b):
        fa = float(a)
        fb = float(b)
        dot += fa * fb
        norm_a += fa * fa
        norm_b += fb * fb

    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    if denom == 0.0:
        return 0.0
    return dot / denom


def _make_chunk_id(document_id: int, chunk_index: int) -> str:
    """Deterministic unique ID per chunk within a document."""
    return f"doc_{int(document_id)}_chunk_{int(chunk_index)}"


def _validate_min_score(min_score: float | None) -> float | None:
    """Validate optional cosine similarity threshold."""
    if min_score is None:
        return None
    if isinstance(min_score, bool) or not isinstance(min_score, (int, float)):
        raise ValueError("min_score must be a number.")
    score_val = float(min_score)
    if not math.isfinite(score_val) or not (-1.0 <= score_val <= 1.0):
        raise ValueError("min_score must be a finite number between -1.0 and 1.0.")
    return score_val


def _validate_table_name(table_name: str) -> str:
    """Validate SQL identifier safety for PostgreSQL table names."""
    if not isinstance(table_name, str) or not _VALID_TABLE_NAME_RE.match(table_name):
        raise VectorStoreError(
            f"Invalid table_name '{table_name}'. Must start with a letter or underscore "
            "and contain only letters, digits, and underscores (max 63 chars)."
        )
    return table_name


def _validate_numeric_vector(
    vector: Any,
    expected_dim: int | None,
) -> tuple[list[float], int]:
    """
    Validate that `vector` is a non-empty list/sequence of finite numbers,
    is not a zero vector, and matches `expected_dim` if provided.
    Returns `(clean_vec, resolved_dim)`.
    """
    if vector is None or not isinstance(vector, (list, tuple)):
        raise VectorStoreError("Embedding vector must be a non-empty list or tuple.")
    if len(vector) == 0:
        raise VectorStoreError("Embedding vector cannot be empty.")

    try:
        clean_vec = [float(x) for x in vector]
    except (TypeError, ValueError, OverflowError) as exc:
        raise VectorStoreError("Embedding vector contains non-numeric values.") from exc

    if not all(math.isfinite(x) for x in clean_vec):
        raise VectorStoreError("Embedding vector contains non-finite values (NaN/Inf).")

    if not any(value != 0.0 for value in clean_vec):
        raise VectorStoreError("Embedding vector cannot be a zero vector.")

    dim = len(clean_vec)
    if expected_dim is not None and dim != expected_dim:
        raise VectorDimensionError(
            f"Expected vector dimension {expected_dim}, got {dim}."
        )

    return clean_vec, dim


class VectorStore(ABC):
    """Abstract interface for storing and querying embedded chunks."""

    dimensions: int | None
    embedding_model: str | None

    @abstractmethod
    def upsert(self, embedded_chunks: list[dict[str, Any]]) -> int:
        """Insert or update embedded chunks. Returns count of upserted items."""

    @abstractmethod
    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        document_id: int | None = None,
        content_type: str | None = None,
        section_title: str | None = None,
        min_score: float | None = None,
    ) -> list[SearchHit]:
        """Search for top-k most similar chunks with optional metadata filters."""

    @abstractmethod
    def delete_by_document(self, document_id: int) -> int:
        """Delete all stored chunks for a given document_id. Returns deleted count."""

    @abstractmethod
    def count(self, document_id: int | None = None) -> int:
        """Return total stored chunks (optionally filtered by document_id)."""


class LocalVectorStore(VectorStore):
    """
    Lightweight local vector store using cosine similarity and atomic JSON persistence.
    Enforces consistent dimensions and embedding model across records.
    """

    def __init__(
        self,
        dimensions: int | None = 768,
        embedding_model: str | None = "gemini-embedding-001",
        persist_path: str | Path | None = None,
    ) -> None:
        if dimensions is not None and (isinstance(dimensions, bool) or dimensions <= 0):
            raise VectorStoreError("dimensions must be a positive integer.")

        self.dimensions: int | None = dimensions
        self.embedding_model: str | None = (
            embedding_model.strip()
            if isinstance(embedding_model, str) and embedding_model.strip()
            else None
        )
        self.persist_path: Path | None = Path(persist_path) if persist_path else None
        self._records: dict[str, dict[str, Any]] = {}

        if self.persist_path is not None and self.persist_path.exists():
            self.load()

    def _validate_vector(self, vector: Any, working_dim: int | None) -> tuple[list[float], int]:
        return _validate_numeric_vector(vector, working_dim)

    def _validate_model(self, model_name: Any, working_model: str | None) -> tuple[str | None, str | None]:
        normalized = str(model_name).strip() if model_name is not None else ""
        if working_model is not None:
            if not normalized:
                raise EmbeddingModelMismatchError(
                    f"Missing embedding_model; store expects '{working_model}'."
                )
            if normalized != working_model:
                raise EmbeddingModelMismatchError(
                    f"Embedding model mismatch: store expects '{working_model}', "
                    f"got '{normalized}'."
                )
            return working_model, working_model

        if normalized:
            return normalized, normalized
        return None, None

    def upsert(self, embedded_chunks: list[dict[str, Any]]) -> int:
        if not embedded_chunks:
            return 0

        working_dim = self.dimensions
        working_model = self.embedding_model
        staged_records = dict(self._records)

        for item in embedded_chunks:
            vec, resolved_dim = self._validate_vector(item.get("embedding"), working_dim)
            working_dim = resolved_dim

            model_name, updated_model = self._validate_model(item.get("embedding_model"), working_model)
            working_model = updated_model

            if "document_id" not in item or "chunk_index" not in item or "page_number" not in item:
                raise VectorStoreError(
                    "Chunk record missing required keys: document_id, page_number, chunk_index."
                )

            doc_id = int(item["document_id"])
            chunk_idx = int(item["chunk_index"])
            page_num = int(item["page_number"])
            record_id = _make_chunk_id(doc_id, chunk_idx)

            staged_records[record_id] = {
                "id": record_id,
                "document_id": doc_id,
                "page_number": page_num,
                "chunk_index": chunk_idx,
                "content_type": str(item.get("content_type", "text")),
                "section_title": str(item.get("section_title", "General")),
                "content": str(item["content"]),
                "embedding_model": model_name,
                "embedding": vec,
            }

        self.dimensions = working_dim
        self.embedding_model = working_model
        self._records = staged_records

        if self.persist_path is not None:
            self.save()

        return len(embedded_chunks)

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        document_id: int | None = None,
        content_type: str | None = None,
        section_title: str | None = None,
        min_score: float | None = None,
    ) -> list[SearchHit]:
        if isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be positive.")

        score_threshold = _validate_min_score(min_score)
        q_vec, resolved_dim = self._validate_vector(query_embedding, self.dimensions)
        if self.dimensions is None:
            self.dimensions = resolved_dim

        scored_hits: list[SearchHit] = []

        for rec in self._records.values():
            if document_id is not None and rec["document_id"] != int(document_id):
                continue
            if content_type is not None and rec["content_type"] != content_type:
                continue
            if (
                section_title is not None
                and rec["section_title"].strip().lower() != section_title.strip().lower()
            ):
                continue

            score = _cosine_similarity(q_vec, rec["embedding"])
            if score_threshold is not None and score < score_threshold:
                continue

            scored_hits.append(
                SearchHit(
                    id=rec["id"],
                    score=score,
                    document_id=rec["document_id"],
                    page_number=rec["page_number"],
                    chunk_index=rec["chunk_index"],
                    content_type=rec["content_type"],
                    section_title=rec["section_title"],
                    content=rec["content"],
                    embedding_model=rec.get("embedding_model"),
                )
            )

        scored_hits.sort(key=lambda hit: hit.score, reverse=True)
        return scored_hits[:top_k]

    def delete_by_document(self, document_id: int) -> int:
        target_doc_id = int(document_id)
        to_delete = [
            rec_id
            for rec_id, rec in self._records.items()
            if rec["document_id"] == target_doc_id
        ]
        for rec_id in to_delete:
            del self._records[rec_id]

        if to_delete and self.persist_path is not None:
            self.save()

        return len(to_delete)

    def count(self, document_id: int | None = None) -> int:
        if document_id is None:
            return len(self._records)
        target_doc_id = int(document_id)
        return sum(1 for rec in self._records.values() if rec["document_id"] == target_doc_id)

    def save(self) -> None:
        if self.persist_path is None:
            return
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dimensions": self.dimensions,
            "embedding_model": self.embedding_model,
            "records": list(self._records.values()),
        }
        temp_path = self.persist_path.with_suffix(self.persist_path.suffix + ".tmp")
        temp_path.write_text(
            json.dumps(payload, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        temp_path.replace(self.persist_path)

    def load(self) -> None:
        if self.persist_path is None or not self.persist_path.exists():
            return

        try:
            raw = json.loads(self.persist_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise VectorStoreError(
                f"Failed to read persisted vector store '{self.persist_path}': {exc}"
            ) from exc

        if not isinstance(raw, dict) or not isinstance(raw.get("records"), list):
            raise VectorStoreError("Corrupted persisted vector store: invalid root structure.")

        file_dim = raw.get("dimensions")
        if file_dim is not None:
            if not isinstance(file_dim, int) or isinstance(file_dim, bool) or file_dim <= 0:
                raise VectorStoreError("Corrupted persisted vector store: invalid 'dimensions'.")
            if self.dimensions is not None and self.dimensions != file_dim:
                raise VectorDimensionError(
                    f"Persisted store dimension ({file_dim}) does not match configured dimension ({self.dimensions})."
                )
            expected_dim: int | None = file_dim
        else:
            expected_dim = self.dimensions

        file_model = raw.get("embedding_model")
        if file_model is not None and str(file_model).strip():
            norm_file_model = str(file_model).strip()
            if self.embedding_model is not None and self.embedding_model != norm_file_model:
                raise EmbeddingModelMismatchError(
                    f"Persisted store model ('{norm_file_model}') does not match configured model ('{self.embedding_model}')."
                )
            expected_model: str | None = norm_file_model
        else:
            expected_model = self.embedding_model

        loaded: dict[str, dict[str, Any]] = {}
        for idx, rec in enumerate(raw["records"]):
            if not isinstance(rec, dict):
                raise VectorStoreError(f"Corrupted persisted record at index {idx}: expected object.")

            rec_id = rec.get("id")
            if not isinstance(rec_id, str) or not rec_id.strip():
                raise VectorStoreError(
                    f"Corrupted persisted record at index {idx}: missing or invalid 'id'."
                )

            for req_int_key in ("document_id", "page_number", "chunk_index"):
                val = rec.get(req_int_key)
                if not isinstance(val, int) or isinstance(val, bool):
                    raise VectorStoreError(
                        f"Corrupted persisted record '{rec_id}': invalid '{req_int_key}'."
                    )

            if "content" not in rec or not isinstance(rec["content"], str):
                raise VectorStoreError(
                    f"Corrupted persisted record '{rec_id}': invalid 'content'."
                )

            rec_model = rec.get("embedding_model")
            if expected_model is not None:
                if not isinstance(rec_model, str) or rec_model.strip() != expected_model:
                    raise EmbeddingModelMismatchError(
                        f"Record '{rec_id}' has model '{rec_model}', expected '{expected_model}'."
                    )

            clean_vec, resolved_dim = _validate_numeric_vector(rec.get("embedding"), expected_dim)
            expected_dim = resolved_dim

            loaded[rec_id] = {
                "id": rec_id,
                "document_id": rec["document_id"],
                "page_number": rec["page_number"],
                "chunk_index": rec["chunk_index"],
                "content_type": str(rec.get("content_type", "text")),
                "section_title": str(rec.get("section_title", "General")),
                "content": rec["content"],
                "embedding_model": (
                    rec_model.strip()
                    if isinstance(rec_model, str) and rec_model.strip()
                    else expected_model
                ),
                "embedding": clean_vec,
            }

        self.dimensions = expected_dim
        self.embedding_model = expected_model
        self._records = loaded


class PgVectorStore(VectorStore):
    """
    PostgreSQL + pgvector implementation for production/project persistence.
    Requires: `pip install psycopg[binary] pgvector`
    """

    def __init__(
        self,
        dsn: str,
        dimensions: int = 768,
        embedding_model: str = "gemini-embedding-001",
        table_name: str = "document_chunks",
        use_hnsw: bool = False,
        hnsw_m: int = 16,
        hnsw_ef_construction: int = 64,
        ensure_schema: bool = True,
    ) -> None:
        if isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions <= 0:
            raise VectorStoreError("dimensions must be a positive integer.")
        if not embedding_model or not embedding_model.strip():
            raise VectorStoreError("embedding_model must be a non-empty string.")
        if isinstance(hnsw_m, bool) or not isinstance(hnsw_m, int) or hnsw_m <= 0:
            raise VectorStoreError("hnsw_m must be a positive integer.")
        if isinstance(hnsw_ef_construction, bool) or not isinstance(hnsw_ef_construction, int) or hnsw_ef_construction <= 0:
            raise VectorStoreError("hnsw_ef_construction must be a positive integer.")

        self.dsn = dsn
        self.dimensions: int | None = int(dimensions)
        self.embedding_model: str | None = embedding_model.strip()
        self.table_name = _validate_table_name(table_name)
        self.use_hnsw = bool(use_hnsw)
        self.hnsw_m = int(hnsw_m)
        self.hnsw_ef_construction = int(hnsw_ef_construction)
        if ensure_schema:
            self._ensure_schema()

    def _connect(self) -> Any:
        try:
            import psycopg
            from pgvector.psycopg import register_vector
        except ImportError as exc:
            raise VectorStoreError(
                "Install 'psycopg[binary]' and 'pgvector' to use PgVectorStore."
            ) from exc

        conn = psycopg.connect(self.dsn)
        register_vector(conn)
        return conn

    def _validate_existing_table_schema(self, cur: Any) -> None:
        """Verify existing table columns and vector dimension match configured settings."""
        cur.execute(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = %s;
            """,
            (self.table_name,),
        )
        existing_cols = {row[0] for row in cur.fetchall()}
        if not existing_cols:
            return

        missing_cols = _REQUIRED_PG_COLUMNS - existing_cols
        if missing_cols:
            raise SchemaCompatibilityError(
                f"Existing table '{self.table_name}' is missing required columns: "
                f"{sorted(missing_cols)}."
            )

        cur.execute(
            """
            SELECT format_type(a.atttypid, a.atttypmod)
            FROM pg_attribute a
            JOIN pg_class c ON a.attrelid = c.oid
            JOIN pg_namespace n ON c.relnamespace = n.oid
            WHERE n.nspname = 'public'
              AND c.relname = %s
              AND a.attname = 'embedding'
              AND a.attnum > 0
              AND NOT a.attisdropped;
            """,
            (self.table_name,),
        )
        type_row = cur.fetchone()
        if type_row and type_row[0]:
            pg_type = str(type_row[0]).strip()
            expected_type = f"vector({self.dimensions})"
            if pg_type != expected_type:
                raise SchemaCompatibilityError(
                    f"Table '{self.table_name}'.embedding has type '{pg_type}', "
                    f"expected '{expected_type}'."
                )

    def _ensure_schema(self) -> None:
        ddl = f"""
        CREATE EXTENSION IF NOT EXISTS vector;
        CREATE TABLE IF NOT EXISTS {self.table_name} (
            id TEXT PRIMARY KEY,
            document_id INTEGER NOT NULL,
            page_number INTEGER NOT NULL,
            chunk_index INTEGER NOT NULL,
            content_type TEXT NOT NULL DEFAULT 'text',
            section_title TEXT NOT NULL DEFAULT 'General',
            content TEXT NOT NULL,
            embedding_model TEXT NOT NULL,
            embedding vector({self.dimensions}) NOT NULL,
            UNIQUE (document_id, chunk_index)
        );
        """
        hnsw_sql = (
            f"CREATE INDEX IF NOT EXISTS idx_{self.table_name}_embedding_hnsw "
            f"ON {self.table_name} USING hnsw (embedding vector_cosine_ops) "
            f"WITH (m = {self.hnsw_m}, ef_construction = {self.hnsw_ef_construction});"
        )

        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(ddl)
                self._validate_existing_table_schema(cur)
                if self.use_hnsw:
                    cur.execute(hnsw_sql)
            conn.commit()

    def _validate_chunk(
        self, item: dict[str, Any]
    ) -> tuple[str, int, int, int, str, str, str, str, list[float]]:
        vec, _ = _validate_numeric_vector(item.get("embedding"), self.dimensions)
        model_name = str(item.get("embedding_model") or "").strip()
        if self.embedding_model and model_name != self.embedding_model:
            raise EmbeddingModelMismatchError(
                f"Embedding model mismatch: store expects '{self.embedding_model}', got '{model_name}'."
            )

        required_keys = {
            "document_id",
            "chunk_index",
            "page_number",
            "content",
        }

        missing = required_keys - item.keys()

        if missing:
            raise VectorStoreError(
            f"Chunk record missing required keys: {sorted(missing)}."
        )
        
        doc_id = int(item["document_id"])
        chunk_idx = int(item["chunk_index"])
        page_num = int(item["page_number"])
        rec_id = _make_chunk_id(doc_id, chunk_idx)
        return (
            rec_id,
            doc_id,
            page_num,
            chunk_idx,
            str(item.get("content_type", "text")),
            str(item.get("section_title", "General")),
            str(item["content"]),
            model_name or (self.embedding_model or ""),
            vec,
        )

    def upsert(self, embedded_chunks: list[dict[str, Any]]) -> int:
        if not embedded_chunks:
            return 0

        rows = [self._validate_chunk(item) for item in embedded_chunks]
        sql = f"""
        INSERT INTO {self.table_name} (
            id, document_id, page_number, chunk_index,
            content_type, section_title, content, embedding_model, embedding
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
        ON CONFLICT (id) DO UPDATE SET
            document_id = EXCLUDED.document_id,
            page_number = EXCLUDED.page_number,
            chunk_index = EXCLUDED.chunk_index,
            content_type = EXCLUDED.content_type,
            section_title = EXCLUDED.section_title,
            content = EXCLUDED.content,
            embedding_model = EXCLUDED.embedding_model,
            embedding = EXCLUDED.embedding;
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.executemany(sql, rows)
            conn.commit()
        return len(rows)

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        document_id: int | None = None,
        content_type: str | None = None,
        section_title: str | None = None,
        min_score: float | None = None,
    ) -> list[SearchHit]:
        if isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be positive.")

        score_threshold = _validate_min_score(min_score)
        q_vec, _ = _validate_numeric_vector(query_embedding, self.dimensions)

        where_clauses: list[str] = []
        filter_params: list[Any] = []

        if document_id is not None:
            where_clauses.append("document_id = %s")
            filter_params.append(int(document_id))
        if content_type is not None:
            where_clauses.append("content_type = %s")
            filter_params.append(content_type)
        if section_title is not None:
            where_clauses.append("LOWER(section_title) = LOWER(%s)")
            filter_params.append(section_title.strip())

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        # Bind query vector once via a CTE so distance order and similarity score use one parameter
        sql = f"""
        WITH q AS (
            SELECT %s::vector AS qvec
        )
        SELECT
            t.id,
            (1.0 - (t.embedding <=> q.qvec)) AS similarity,
            t.document_id,
            t.page_number,
            t.chunk_index,
            t.content_type,
            t.section_title,
            t.content,
            t.embedding_model
        FROM {self.table_name} t
        CROSS JOIN q
        {where_sql}
        ORDER BY t.embedding <=> q.qvec ASC
        LIMIT %s;
        """
        params: list[Any] = [q_vec, *filter_params, int(top_k)]

        hits: list[SearchHit] = []
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                for row in cur.fetchall():
                    sim = float(row[1])
                    if score_threshold is not None and sim < score_threshold:
                        continue
                    hits.append(
                        SearchHit(
                            id=str(row[0]),
                            score=sim,
                            document_id=int(row[2]),
                            page_number=int(row[3]),
                            chunk_index=int(row[4]),
                            content_type=str(row[5]),
                            section_title=str(row[6]),
                            content=str(row[7]),
                            embedding_model=row[8],
                        )
                    )
        return hits

    def delete_by_document(self, document_id: int) -> int:
        sql = f"DELETE FROM {self.table_name} WHERE document_id = %s;"
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (int(document_id),))
                deleted = cur.rowcount or 0
            conn.commit()
        return deleted

    def count(self, document_id: int | None = None) -> int:
        with self._connect() as conn:
            with conn.cursor() as cur:
                if document_id is None:
                    cur.execute(f"SELECT COUNT(*) FROM {self.table_name};")
                else:
                    cur.execute(
                        f"SELECT COUNT(*) FROM {self.table_name} WHERE document_id = %s;",
                        (int(document_id),),
                    )
                row = cur.fetchone()
                return int(row[0]) if row else 0