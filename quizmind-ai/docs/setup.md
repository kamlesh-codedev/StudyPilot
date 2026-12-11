# Backend setup

## Requirements

- Python 3.10 or later
- Docker with Compose
- A Gemini API key for PDF embeddings, topic analysis, quiz generation, and
  short-answer grading
- An externally issued HS256 JWT with `sub` set to an existing user's email

## Local start

From the `quizmind-ai` project directory:

```powershell
Copy-Item .env.example .env
docker compose up -d postgres
```

Set `AUTH_JWT_SECRET` and `GEMINI_API_KEY` in `.env`. The sample database URL
matches the Compose port and credentials; replace it outside local development.

Then from `backend`:

```powershell
python -m pip install -r requirements-dev.txt
alembic -c alembic.ini upgrade head
uvicorn app.main:app --reload
```

The API is available at `http://127.0.0.1:8000/api/v1`; interactive OpenAPI
documentation is at `/docs`, and the unauthenticated health check is `/health`.

Set `DOCUMENT_STORAGE_DIR` to a persistent local directory if the default
`quizmind-ai/storage/documents` location is unsuitable. `MAX_PDF_UPLOAD_BYTES`
defaults to 25 MiB. The processor uses 768-dimensional vectors to match the
database schema.

The PDF processor is an in-process background task, not a durable queue. Do not
rely on local storage or in-process jobs for a multi-instance production setup.