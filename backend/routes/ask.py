from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from backend.models.schemas import AskRequest, AskResponse, MCQSubmitRequest, MCQSubmitResponse
from backend.services.llm_client import LLMConnectionError, LLMResponseError
from backend.services.tutor_service import TutorService


router = APIRouter(tags=["tutor"])


@router.post("/ask", response_model=AskResponse)
async def ask(payload: AskRequest, request: Request) -> AskResponse:
    service: TutorService = request.app.state.tutor_service
    try:
        return await run_in_threadpool(service.ask, payload)
    except LLMConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMResponseError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Failed to generate tutor response: {exc}") from exc


@router.post("/mcq/submit", response_model=MCQSubmitResponse)
async def submit_mcq(payload: MCQSubmitRequest, request: Request) -> MCQSubmitResponse:
    service: TutorService = request.app.state.tutor_service
    suggestion = await run_in_threadpool(
        service.submit_mcq_attempt,
        payload.user_id,
        payload.topic,
        payload.is_correct,
    )
    return MCQSubmitResponse(status="updated", suggestion=suggestion)
