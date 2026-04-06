from __future__ import annotations

import logging
from typing import Dict, List

import requests
from requests import RequestException

from backend.llm.prompt_builder import build_prompt


LOGGER = logging.getLogger("api.llm_service")


class OllamaConnectionError(RuntimeError):
    """Raised when Ollama server is unreachable."""


class OllamaAPIError(RuntimeError):
    """Raised when Ollama returns an invalid/failed response."""


def ask_llm(
    prompt: str,
    base_url: str = "http://localhost:11434",
    model: str = "gemma:2b",
    timeout_seconds: int = 60,
    num_ctx: int = 1024,
    num_predict: int = 320,
    num_thread: int = 1,
) -> str:
    try:
        response = requests.post(
            f"{base_url.rstrip('/')}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "num_ctx": max(256, int(num_ctx)),
                    "num_predict": max(64, int(num_predict)),
                    "num_thread": max(1, int(num_thread)),
                },
            },
            timeout=timeout_seconds,
        )
    except RequestException as exc:
        raise OllamaConnectionError(
            f"Could not connect to Ollama at {base_url}. "
            "Please ensure Ollama is running."
        ) from exc

    if response.status_code != 200:
        detail = response.text.strip() or "Unknown Ollama error."
        raise OllamaAPIError(f"Ollama returned status {response.status_code}: {detail}")

    try:
        payload = response.json()
    except ValueError as exc:
        raise OllamaAPIError("Ollama returned non-JSON response.") from exc

    answer = str(payload.get("response", "")).strip()
    if not answer:
        raise OllamaAPIError("Ollama response payload is missing 'response' text.")
    return answer


class LLMService:
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "gemma:2b",
        timeout_seconds: int = 60,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.num_ctx = 1024
        self.num_predict = 320
        self.num_thread = 1

    def ask_llm(self, prompt: str) -> str:
        return ask_llm(
            prompt=prompt,
            base_url=self.base_url,
            model=self.model,
            timeout_seconds=self.timeout_seconds,
            num_ctx=self.num_ctx,
            num_predict=self.num_predict,
            num_thread=self.num_thread,
        )

    def generate_answer(self, query: str, context_chunks: List[Dict[str, object]]) -> str:
        context = self._build_context(
            context_chunks=context_chunks,
            max_chunk_chars=700,
            max_total_chars=2400,
        )
        prompt = build_prompt(context=context, question=query)
        try:
            answer = self.ask_llm(prompt=prompt).strip()
        except (OllamaConnectionError, OllamaAPIError):
            # Fallback for low-memory systems: reduce context and generation budget.
            fallback_context = self._build_context(
                context_chunks=context_chunks[:1],
                max_chunk_chars=450,
                max_total_chars=900,
            )
            fallback_prompt = build_prompt(context=fallback_context, question=query)
            answer = ask_llm(
                prompt=fallback_prompt,
                base_url=self.base_url,
                model=self.model,
                timeout_seconds=self.timeout_seconds,
                num_ctx=512,
                num_predict=220,
                num_thread=1,
            ).strip()
        return answer or "Not in provided material"

    def test_connection(self) -> str:
        return self.ask_llm("Reply with exactly: OLLAMA_OK")

    @staticmethod
    def _build_context(
        context_chunks: List[Dict[str, object]],
        max_chunk_chars: int = 700,
        max_total_chars: int = 2400,
    ) -> str:
        if not context_chunks:
            return ""
        blocks: List[str] = []
        total_chars = 0
        for item in context_chunks:
            topic = str(item.get("topic", "Unknown")).strip() or "Unknown"
            content = str(item.get("content", "")).strip()
            if not content:
                continue
            trimmed_content = content[:max_chunk_chars].strip()
            if not trimmed_content:
                continue
            block = f"[Topic: {topic}]\n{trimmed_content}"
            if total_chars + len(block) > max_total_chars:
                break
            blocks.append(block)
            total_chars += len(block)
        return "\n\n".join(blocks)
