from __future__ import annotations

import json
from typing import Any, Dict, Protocol

import requests
from requests import RequestException


class LLMConnectionError(RuntimeError):
    """Raised when the LLM backend is unreachable."""


class LLMResponseError(RuntimeError):
    """Raised when the LLM backend returns invalid payload."""


class LLMClient(Protocol):
    """Common interface implemented by LLM providers."""

    def generate(self, prompt: str, temperature: float = 0.2, max_tokens: int = 900) -> str:
        ...

    def test_connection(self) -> str:
        ...


class OllamaClient:
    """Ollama LLM client using /api/generate."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: int = 80,
        num_ctx: int = 2048,
        num_predict: int = 700,
        num_thread: int = 2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.num_thread = num_thread

    def generate(self, prompt: str, temperature: float = 0.2, max_tokens: int = 900) -> str:
        payload: Dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": max(0.0, float(temperature)),
                "num_ctx": max(256, self.num_ctx),
                "num_predict": max(128, min(max_tokens, self.num_predict)),
                "num_thread": max(1, self.num_thread),
            },
        }

        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.timeout_seconds,
            )
        except RequestException as exc:
            raise LLMConnectionError(f"Cannot connect to LLM backend at {self.base_url}") from exc

        if response.status_code != 200:
            detail = response.text.strip() or "Unknown Ollama error"
            raise LLMResponseError(f"Ollama returned status {response.status_code}: {detail}")

        try:
            body = response.json()
        except json.JSONDecodeError as exc:
            raise LLMResponseError("Ollama returned non-JSON payload") from exc

        generated = str(body.get("response", "")).strip()
        if not generated:
            raise LLMResponseError("Ollama response missing text")
        return generated

    def test_connection(self) -> str:
        return self.generate("Reply exactly with: OLLAMA_OK", temperature=0.0, max_tokens=20)


class OpenAICompatibleClient:
    """OpenAI-compatible client for OpenAI and Groq Chat Completions APIs."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: int = 80,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds

    def generate(self, prompt: str, temperature: float = 0.2, max_tokens: int = 900) -> str:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are a precise OS tutor. Follow instructions exactly."},
                {"role": "user", "content": prompt},
            ],
            "temperature": max(0.0, float(temperature)),
            "max_tokens": max(64, int(max_tokens)),
        }

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=self.timeout_seconds,
            )
        except RequestException as exc:
            raise LLMConnectionError(f"Cannot connect to LLM backend at {self.base_url}") from exc

        if response.status_code != 200:
            detail = response.text.strip() or "Unknown Chat Completions error"
            raise LLMResponseError(f"LLM returned status {response.status_code}: {detail}")

        try:
            body = response.json()
        except json.JSONDecodeError as exc:
            raise LLMResponseError("LLM returned non-JSON payload") from exc

        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMResponseError("LLM response missing choices[0].message.content") from exc

        generated = str(content).strip()
        if not generated:
            raise LLMResponseError("LLM returned empty completion")
        return generated

    def test_connection(self) -> str:
        return self.generate("Reply exactly with: API_OK", temperature=0.0, max_tokens=20)


def build_llm_client(
    provider: str,
    base_url: str,
    model: str,
    timeout_seconds: int,
    api_key: str = "",
    num_ctx: int = 2048,
    num_predict: int = 700,
    num_thread: int = 2,
) -> LLMClient:
    """Factory that returns a configured LLM client."""
    clean_provider = provider.strip().lower()
    if clean_provider == "ollama":
        return OllamaClient(
            base_url=base_url,
            model=model,
            timeout_seconds=timeout_seconds,
            num_ctx=num_ctx,
            num_predict=num_predict,
            num_thread=num_thread,
        )

    if clean_provider in {"openai", "groq"}:
        if not api_key:
            raise ValueError("API key is required for OpenAI/Groq providers.")
        return OpenAICompatibleClient(
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout_seconds=timeout_seconds,
        )

    raise ValueError(f"Unsupported LLM provider: {provider}")
