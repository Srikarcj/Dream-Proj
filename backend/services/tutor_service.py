from __future__ import annotations

from typing import Any, Dict, List

from backend.models.schemas import AskRequest, AskResponse, DifficultyLevel, MCQDifficulty
from backend.rag.hybrid_retriever import HybridRetriever
from backend.services.concept_service import ConceptService
from backend.services.llm_client import LLMClient, LLMResponseError
from backend.services.progress_service import ProgressService
from backend.services.prompt_templates import build_teaching_prompt, build_verification_regen_prompt
from backend.services.pyq_service import PYQService
from backend.services.verification_service import VerificationService
from backend.utils.json_utils import JSONParseError, extract_first_json_object
from backend.utils.text import normalize_whitespace


class TutorService:
    """Orchestrates retrieval, generation, verification, and response assembly for /ask."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm_client: LLMClient,
        concept_service: ConceptService,
        pyq_service: PYQService,
        progress_service: ProgressService,
        verification_service: VerificationService,
        top_k: int = 6,
        max_regen_attempts: int = 1,
        pyq_top_k: int = 2,
    ) -> None:
        self.retriever = retriever
        self.llm_client = llm_client
        self.concept_service = concept_service
        self.pyq_service = pyq_service
        self.progress_service = progress_service
        self.verification_service = verification_service
        self.top_k = max(1, top_k)
        self.max_regen_attempts = max(0, max_regen_attempts)
        self.pyq_top_k = max(1, pyq_top_k)

    def ask(self, payload: AskRequest) -> AskResponse:
        topic = self.concept_service.detect_primary_topic(payload.question)
        self.progress_service.track_question(user_id=payload.user_id, topic=topic)

        chunks = self.retriever.retrieve(payload.question, top_k=self.top_k)
        generation = self._generate_with_verification(
            question=payload.question,
            level=payload.level,
            chunks=chunks,
        )

        related = self.concept_service.related_concepts(payload.question, top_n=5)
        pyqs = self.pyq_service.retrieve(
            question=payload.question,
            topic=topic,
            top_k=self.pyq_top_k,
        )

        follow_up = [
            "Generate more MCQs",
            "Deep explanation",
            "Practice PYQs",
        ]

        suggestion = self.progress_service.suggestion(user_id=payload.user_id, topic=topic)
        if "weak" in suggestion.lower():
            follow_up.append(suggestion)

        response_payload: Dict[str, Any] = {
            "simple_explanation": generation["simple_explanation"],
            "technical_definition": generation["technical_definition"],
            "analogy": generation["analogy"],
            "diagram_explanation": generation["diagram_explanation"],
            "mcqs": generation["mcqs"],
            "common_mistakes": generation["common_mistakes"],
            "pyqs": [pyq.model_dump() for pyq in pyqs],
            "related_concepts": related,
            "follow_up": follow_up,
        }

        return AskResponse.model_validate(response_payload)

    def submit_mcq_attempt(self, user_id: str, topic: str, is_correct: bool) -> str:
        self.progress_service.record_mcq_attempt(user_id=user_id, topic=topic, is_correct=is_correct)
        return self.progress_service.suggestion(user_id=user_id, topic=topic)

    def _generate_with_verification(
        self,
        question: str,
        level: DifficultyLevel,
        chunks,
    ) -> Dict[str, Any]:
        prompt = build_teaching_prompt(question=question, level=level, context_chunks=chunks)
        last_reason = ""

        for attempt in range(self.max_regen_attempts + 1):
            parsed = self._invoke_and_parse(prompt=prompt)
            normalized = self._normalize_payload(parsed, level=level, context_fallback=chunks[0].content if chunks else "")

            verification = self.verification_service.verify(answer_payload=normalized, context_chunks=chunks)
            if verification.is_valid:
                return normalized

            last_reason = verification.reason
            if attempt < self.max_regen_attempts:
                prompt = build_verification_regen_prompt(
                    question=question,
                    level=level,
                    context_chunks=chunks,
                    rejection_reason=verification.reason,
                )

        raise LLMResponseError(f"Failed verification after regeneration: {last_reason}")

    def _invoke_and_parse(self, prompt: str) -> Dict[str, Any]:
        raw = self.llm_client.generate(prompt, temperature=0.2, max_tokens=1100)
        try:
            return extract_first_json_object(raw)
        except JSONParseError as exc:
            raise LLMResponseError(f"Model returned invalid JSON: {exc}") from exc

    def _normalize_payload(
        self,
        payload: Dict[str, Any],
        level: DifficultyLevel,
        context_fallback: str,
    ) -> Dict[str, Any]:
        fallback = normalize_whitespace(context_fallback)[:280] or "Context is insufficient for full explanation."

        simple_explanation = self._text_or_default(payload.get("simple_explanation"), fallback)
        technical_definition = self._text_or_default(payload.get("technical_definition"), fallback)
        analogy = self._text_or_default(
            payload.get("analogy"),
            "Think of it as a traffic-control rule system that avoids conflicting actions at the same time.",
        )
        diagram_explanation = self._text_or_default(payload.get("diagram_explanation"), fallback)

        mcqs = self._normalize_mcqs(payload.get("mcqs", []), level=level, fallback_text=fallback)
        common_mistakes = self._normalize_mistakes(payload.get("common_mistakes", []), fallback)

        return {
            "simple_explanation": simple_explanation,
            "technical_definition": technical_definition,
            "analogy": analogy,
            "diagram_explanation": diagram_explanation,
            "mcqs": mcqs,
            "common_mistakes": common_mistakes,
        }

    @staticmethod
    def _text_or_default(value: Any, default: str) -> str:
        text = normalize_whitespace(str(value or ""))
        if len(text) >= 3:
            return text
        return default

    def _normalize_mcqs(self, raw_mcqs: Any, level: DifficultyLevel, fallback_text: str) -> List[Dict[str, Any]]:
        items = raw_mcqs if isinstance(raw_mcqs, list) else []
        normalized: List[Dict[str, Any]] = []

        for idx in range(3):
            src = items[idx] if idx < len(items) and isinstance(items[idx], dict) else {}
            options = src.get("options", [])
            if not isinstance(options, list):
                options = []
            options = [self._text_or_default(opt, "N/A") for opt in options[:4]]
            while len(options) < 4:
                options.append(f"Option {chr(ord('A') + len(options))}")

            answer = self._normalize_answer(src.get("answer"), options)
            difficulty = self._difficulty_for_index(level=level, index=idx)

            normalized.append(
                {
                    "question": self._text_or_default(src.get("question"), f"Concept check {idx + 1}: {fallback_text}"),
                    "options": options,
                    "answer": answer,
                    "explanation": self._text_or_default(src.get("explanation"), fallback_text),
                    "difficulty": difficulty.value,
                }
            )

        return normalized

    @staticmethod
    def _normalize_answer(answer: Any, options: List[str]) -> str:
        raw = normalize_whitespace(str(answer or "")).upper()
        if raw in {"A", "B", "C", "D"}:
            return raw

        for idx, option in enumerate(options):
            if raw == normalize_whitespace(option).upper():
                return chr(ord("A") + idx)

        return "A"

    @staticmethod
    def _difficulty_for_index(level: DifficultyLevel, index: int) -> MCQDifficulty:
        if index < 2:
            return MCQDifficulty.easy
        if level == DifficultyLevel.beginner:
            return MCQDifficulty.medium
        return MCQDifficulty.hard

    @staticmethod
    def _normalize_mistakes(raw: Any, fallback_text: str) -> List[str]:
        if not isinstance(raw, list):
            raw = []

        cleaned = [normalize_whitespace(str(item)) for item in raw if normalize_whitespace(str(item))]
        while len(cleaned) < 2:
            cleaned.append(f"Skipping the core condition from context: {fallback_text[:120]}")
        return cleaned[:6]
