from __future__ import annotations

from typing import List

from backend.api.services.llm_service import LLMService
from backend.api.services.rag_service import RAGService


class ProfessorService:
    def __init__(self, rag_service: RAGService, llm_service: LLMService, top_k: int = 5) -> None:
        self.rag_service = rag_service
        self.llm_service = llm_service
        self.top_k = top_k

    def answer(self, query: str) -> str:
        context_chunks = self.rag_service.retrieve_context(query=query, top_k=self.top_k)
        return self.llm_service.generate_answer(query=query, context_chunks=context_chunks)

