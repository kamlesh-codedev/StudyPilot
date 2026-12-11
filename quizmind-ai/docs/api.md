# QuizMind AI workflow API

All workflow routes use the `/api/v1` prefix and require an
`Authorization: Bearer <JWT>` header, except `/health`.

## PDF to study material

1. `POST /api/v1/documents/upload` with a multipart `file` field accepts a PDF
   and returns `202 Accepted` with a `pending` document ID.
2. The background processor changes the status to `processing`, extracts
   embedded text and tables, cleans and chunks the pages, creates 768-dimensional
   Gemini embeddings, identifies topics, then stores chunks and their source
   references. Poll `GET /api/v1/documents/{document_id}/status`; `ready` means
   the topics and chunks are available, while `failed` includes a safe error
   message. `GET /api/v1/documents/{document_id}/topics` lists the topics.
3. Only text-based PDFs are supported. Image-only/scanned PDFs fail extraction;
   OCR is not implemented.

## Quiz generation and evaluation

Generate a topic-grounded quiz:

```http
POST /api/v1/quizzes/generate
Content-Type: application/json

{
  "document_id": 1,
  "topic_id": 2,
  "difficulty": "medium",
  "question_count": 5,
  "question_types": ["mcq", "short_answer"]
}
```

`question_types` is optional; supported values are `mcq`, `true_false`, and
`short_answer`. `question_count` must be between 1 and 20. The backend generates
questions only from the selected topic's saved source chunks and validates each
question against those chunks before persistence. `GET /api/v1/quizzes/{quiz_id}`
does not reveal correct answers.

After the student has submitted attempts for the selected topic, subsequent
generation automatically uses that student's accuracy, recent performance, and
repeated mistakes to target weak, moderate, and mastered concepts. Adaptive
quizzes aim for a 60/25/15 weak/moderate/general question mix, may reuse a
limited number of previously missed questions, and still validate every question
against the topic's saved source chunks. The complete previous quiz is never
reused.

To inspect why a saved question was accepted, call
`GET /api/v1/quizzes/{quiz_id}/proof`. It returns each prompt's persisted
grounding-validation result and cited chunk excerpts with page and section
metadata. It does not return correct answers or explanations. Historical quizzes
without validation metadata are reported as not validated.

Start an attempt before answering so the report records meaningful elapsed time:

```http
POST /api/v1/quizzes/7/attempts
```

Submit answers with the question IDs returned by the quiz endpoint and include
the returned `attempt_id`. Omitted questions are recorded as unanswered and
receive zero credit. Choice questions use the option key, such as `A`;
short-answer questions use `response_text`.

```http
POST /api/v1/quizzes/7/submit
Content-Type: application/json

{
  "attempt_id": 12,
  "answers": [
    {"question_id": 31, "selected_option": "A"},
    {"question_id": 32, "response_text": "A concise response"}
  ]
}
```

The response contains the completed attempt, score, pass result, and per-question
feedback. `GET /api/v1/attempts` and `GET /api/v1/reports` retrieve the saved
results for the authenticated user. For compatibility, `attempt_id` may be
omitted; that creates and completes a new attempt in one request, but cannot
measure time spent answering.

## Authentication contract

The API verifies externally issued HS256 JWTs. The token must contain a numeric
`exp` claim and a `sub` claim equal to the email address of an existing user.
Set `AUTH_JWT_SECRET` to the same secret used by the issuer (at least 32 bytes).
Set `AUTH_JWT_ISSUER` and/or `AUTH_JWT_AUDIENCE` to enforce those claims when the
issuer supplies them. The backend does not create users or issue tokens.

## Operational limitation

PDF processing currently runs through FastAPI in-process background tasks and
uses local filesystem storage. A process restart can interrupt an active job;
production deployments should move processing to a durable worker queue and use
shared object storage.