from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

from dotenv import load_dotenv


load_dotenv()


def _parse_int(name: str, default: int, minimum: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        return max(minimum, int(raw))
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc


def _parse_float(name: str, default: float, minimum: float, maximum: float) -> float:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a float.") from exc
    return max(minimum, min(maximum, value))


def _parse_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, "1" if default else "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    llm_provider: str
    llm_base_url: str
    llm_model: str
    llm_api_key: str
    llm_timeout_seconds: int
    llm_num_ctx: int
    llm_num_predict: int
    llm_num_thread: int
    verify_with_llm: bool

    top_k: int
    retrieval_candidate_k: int
    retrieval_min_score: float
    pyq_top_k: int

    cors_origins: Tuple[str, ...]
    project_root: Path
    progress_db_path: Path

    @classmethod
    def from_env(cls) -> "Settings":
        provider = (os.getenv("LLM_PROVIDER", "ollama").strip() or "ollama").lower()
        if provider not in {"ollama", "openai", "groq"}:
            raise ValueError("LLM_PROVIDER must be one of: ollama, openai, groq.")

        default_base = {
            "ollama": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            "openai": "https://api.openai.com/v1",
            "groq": "https://api.groq.com/openai/v1",
        }[provider]

        llm_base_url = os.getenv("LLM_BASE_URL", default_base).strip() or default_base

        fallback_model = {
            "ollama": os.getenv("OLLAMA_MODEL", "gemma:2b"),
            "openai": "gpt-4.1-mini",
            "groq": "llama-3.3-70b-versatile",
        }[provider]
        llm_model = os.getenv("LLM_MODEL", fallback_model).strip() or fallback_model

        llm_api_key = os.getenv("LLM_API_KEY", "").strip()
        if provider in {"openai", "groq"} and not llm_api_key:
            raise ValueError("LLM_API_KEY is required when LLM_PROVIDER is openai or groq.")

        timeout_name = "LLM_TIMEOUT_SECONDS"
        llm_timeout_seconds = _parse_int(timeout_name, default=80, minimum=5)

        cors_raw = os.getenv("BACKEND_CORS_ORIGINS", "http://localhost:3000")
        cors_origins = tuple(origin.strip() for origin in cors_raw.split(",") if origin.strip())
        if not cors_origins:
            cors_origins = ("http://localhost:3000",)

        project_root = Path(__file__).resolve().parents[2]
        progress_db_raw = os.getenv(
            "USER_PROGRESS_DB",
            str(project_root / "data" / "processed" / "user_progress.db"),
        ).strip()
        progress_db_path = Path(progress_db_raw)
        if not progress_db_path.is_absolute():
            progress_db_path = (project_root / progress_db_path).resolve()

        return cls(
            llm_provider=provider,
            llm_base_url=llm_base_url,
            llm_model=llm_model,
            llm_api_key=llm_api_key,
            llm_timeout_seconds=llm_timeout_seconds,
            llm_num_ctx=_parse_int("OLLAMA_NUM_CTX", default=2048, minimum=256),
            llm_num_predict=_parse_int("OLLAMA_NUM_PREDICT", default=700, minimum=128),
            llm_num_thread=_parse_int("OLLAMA_NUM_THREAD", default=2, minimum=1),
            verify_with_llm=_parse_bool("VERIFY_WITH_LLM", default=False),
            top_k=_parse_int("APP_TOP_K", default=6, minimum=1),
            retrieval_candidate_k=_parse_int("APP_RETRIEVAL_CANDIDATE_K", default=14, minimum=1),
            retrieval_min_score=_parse_float("APP_RETRIEVAL_MIN_SCORE", default=0.12, minimum=0.0, maximum=1.0),
            pyq_top_k=_parse_int("PYQ_TOP_K", default=2, minimum=1),
            cors_origins=cors_origins,
            project_root=project_root,
            progress_db_path=progress_db_path,
        )
