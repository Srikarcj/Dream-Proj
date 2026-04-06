from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from backend.api.config import Settings
from backend.rag.hybrid_retriever import HybridRetriever
from backend.routes import router as ask_router
from backend.services.concept_service import ConceptService
from backend.services.llm_client import (
    LLMConnectionError,
    LLMResponseError,
    build_llm_client,
)
from backend.services.progress_service import ProgressService
from backend.services.pyq_service import PYQService
from backend.services.tutor_service import TutorService
from backend.services.verification_service import VerificationService


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
LOGGER = logging.getLogger("api.main")


settings = Settings.from_env()
llm_client = build_llm_client(
    provider=settings.llm_provider,
    base_url=settings.llm_base_url,
    model=settings.llm_model,
    timeout_seconds=settings.llm_timeout_seconds,
    api_key=settings.llm_api_key,
    num_ctx=settings.llm_num_ctx,
    num_predict=settings.llm_num_predict,
    num_thread=settings.llm_num_thread,
)

retriever = HybridRetriever(
    project_root=settings.project_root,
    top_k=settings.top_k,
    candidate_pool_k=settings.retrieval_candidate_k,
    min_final_score=settings.retrieval_min_score,
)

concept_service = ConceptService()
progress_service = ProgressService(db_path=settings.progress_db_path)
verification_service = VerificationService(
    use_llm_check=settings.verify_with_llm,
    llm_client=llm_client,
)

pyq_service = PYQService(
    project_root=settings.project_root,
    llm_client=llm_client,
    retriever=retriever,
)

tutor_service = TutorService(
    retriever=retriever,
    llm_client=llm_client,
    concept_service=concept_service,
    pyq_service=pyq_service,
    progress_service=progress_service,
    verification_service=verification_service,
    top_k=settings.top_k,
    pyq_top_k=settings.pyq_top_k,
)


app = FastAPI(
    title="AI Professor - GATE Operating Systems",
    version="2.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.state.tutor_service = tutor_service
app.include_router(ask_router)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "ai-professor-os-backend",
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
    }


@app.get("/test-llm")
async def test_llm(request: Request) -> dict:
    client = request.app.state.tutor_service.llm_client
    try:
        reply = await run_in_threadpool(client.test_connection)
        return {
            "status": "ok",
            "provider": settings.llm_provider,
            "base_url": settings.llm_base_url,
            "model": settings.llm_model,
            "reply": reply,
        }
    except LLMConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMResponseError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        LOGGER.exception("LLM test failed: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to test LLM connection") from exc
