# Database setup

The backend uses PostgreSQL for application records and pgvector for document
embeddings. Alembic owns the production schema; the RAG vector-store class can
still create its table for standalone use, but application code should set
`ensure_schema=False` after applying migrations.

## Local setup

1. Start PostgreSQL with pgvector from the project directory:

   ```powershell
   docker compose up -d postgres
   ```

2. Copy `.env.example` to `.env` and set `DATABASE_URL`. The example points to
   the local Compose database. Replace its credentials for any shared or
   deployed environment.

3. Install backend dependencies from `backend`:

   ```powershell
   python -m pip install -r requirements.txt
   ```

4. Apply the schema:

   ```powershell
   alembic -c alembic.ini upgrade head
   ```

## Migration workflow

Run Alembic commands from `backend` with `DATABASE_URL` configured:

```powershell
alembic -c alembic.ini current
alembic -c alembic.ini revision --autogenerate -m "describe schema change"
alembic -c alembic.ini upgrade head
alembic -c alembic.ini history
alembic -c alembic.ini downgrade -1
```

Review every generated migration before applying it, particularly operations
that drop or change columns. The `vector` extension must be available to the
database role used by Alembic. The initial migration creates it with
`CREATE EXTENSION IF NOT EXISTS vector`.

The initial migration refuses to run if it finds an existing application table.
This protects a database that may already contain data created by the standalone
vector store. Back up and inspect such a database, then create a deliberate
baseline/data migration before applying the new schema.

The initial schema uses 768-dimensional vectors to match the current embedding
configuration. Keep `EMBEDDING_DIMENSIONS`, the `DocumentChunk.embedding`
column, and `PgVectorStore(dimensions=...)` aligned. Changing dimensions later
requires a deliberate data migration/re-embedding, not just an application
setting change.

## Application sessions and the vector store

Import `get_db_session` as a FastAPI session dependency. Service functions
should commit explicitly after successful operations; uncaught failures roll
back when the session dependency closes.

Construct `PgVectorStore` with `ensure_schema=False` in the application after
Alembic has run. Pass the DSN from `get_psycopg_dsn()` because the vector store
uses psycopg directly, while SQLAlchemy uses the `postgresql+psycopg` URL.
`ensure_schema=True` remains the constructor default for backward-compatible
standalone scripts.

Run database schema tests from `backend`:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest app/tests
```
