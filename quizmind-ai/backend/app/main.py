from fastapi import FastAPI

from app.api.v1.agent import router as agent_router
from app.api.v1.attempts import router as attempts_router
from app.api.v1.documents import router as documents_router
from app.api.v1.quizzes import router as quizzes_router
from app.api.v1.reports import router as reports_router
from app.api.v1.topics import router as topics_router


app = FastAPI(
    title="QuizMind AI API",
    version="1.0.0",
)

for router in (
    documents_router,
    topics_router,
    quizzes_router,
    attempts_router,
    reports_router,
    agent_router,
):
    app.include_router(router, prefix="/api/v1")


@app.get("/health", tags=["Health"])
def health_check() -> dict[str, str]:
    return {"status": "ok"}