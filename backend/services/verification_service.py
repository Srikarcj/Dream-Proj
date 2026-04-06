from __future__ import annotations

from typing import Iterable, List

from backend.models.domain import RetrievedChunk, VerificationResult
from backend.services.llm_client import LLMClient, LLMResponseError
from backend.services.prompt_templates import build_verification_prompt
from backend.utils.json_utils import JSONParseError, extract_first_json_object
from backend.utils.text import safe_sentence_split, tokenize


class VerificationService:
    """Checks grounding quality before final response is returned to the client."""

    def __init__(
        self,
        use_llm_check: bool = False,
        llm_client: LLMClient | None = None,
        min_coverage: float = 0.60,
    ) -> None:
        self.use_llm_check = use_llm_check
        self.llm_client = llm_client
        self.min_coverage = min_coverage

    def verify(
        self,
        answer_payload: dict,
        context_chunks: List[RetrievedChunk],
    ) -> VerificationResult:
        """Validate response using lexical grounding and optional second LLM verifier."""
        lexical_result = self._lexical_grounding(answer_payload=answer_payload, context_chunks=context_chunks)
        if not lexical_result.is_valid:
            return lexical_result

        if not self.use_llm_check or self.llm_client is None:
            return lexical_result

        llm_verdict = self._llm_verify(answer_payload=answer_payload, context_chunks=context_chunks)
        if llm_verdict is not None:
            return llm_verdict

        return lexical_result

    def _lexical_grounding(
        self,
        answer_payload: dict,
        context_chunks: List[RetrievedChunk],
    ) -> VerificationResult:
        context_tokens = set(tokenize(" ".join(chunk.content for chunk in context_chunks)))
        if not context_tokens:
            joined_text = " ".join(
                str(answer_payload.get(key, ""))
                for key in ["simple_explanation", "technical_definition", "diagram_explanation"]
            ).lower()
            if "insufficient" in joined_text or "not enough" in joined_text:
                return VerificationResult(
                    is_valid=True,
                    reason="No context found; response correctly reports insufficient context.",
                    coverage=1.0,
                )
            return VerificationResult(
                is_valid=False,
                reason="No retrieval context available for verification.",
                coverage=0.0,
            )

        fields_to_check: List[str] = [
            str(answer_payload.get("simple_explanation", "")),
            str(answer_payload.get("technical_definition", "")),
            str(answer_payload.get("diagram_explanation", "")),
        ]

        for mistake in answer_payload.get("common_mistakes", []):
            fields_to_check.append(str(mistake))

        for mcq in answer_payload.get("mcqs", []):
            fields_to_check.append(str(mcq.get("question", "")))
            fields_to_check.append(str(mcq.get("explanation", "")))

        grounded = 0
        total = 0
        for sentence in self._iter_sentences(fields_to_check):
            sent_tokens = tokenize(sentence)
            if len(sent_tokens) < 3:
                continue
            total += 1
            overlap = len(set(sent_tokens) & context_tokens) / len(set(sent_tokens) or {"_"})
            if overlap >= 0.18:
                grounded += 1

        if total == 0:
            return VerificationResult(False, "No verifiable factual sentences found.", 0.0)

        coverage = grounded / total
        if coverage < self.min_coverage:
            return VerificationResult(
                is_valid=False,
                reason=f"Low grounding coverage ({coverage:.2f}); suspected hallucination.",
                coverage=coverage,
            )

        return VerificationResult(
            is_valid=True,
            reason="Grounding checks passed.",
            coverage=coverage,
        )

    def _llm_verify(
        self,
        answer_payload: dict,
        context_chunks: List[RetrievedChunk],
    ) -> VerificationResult | None:
        assert self.llm_client is not None
        prompt = build_verification_prompt(answer_payload=answer_payload, context_chunks=context_chunks)
        try:
            raw = self.llm_client.generate(prompt, temperature=0.0, max_tokens=220)
            parsed = extract_first_json_object(raw)
        except (LLMResponseError, JSONParseError, ValueError):
            return None

        is_valid = bool(parsed.get("is_valid", False))
        reason = str(parsed.get("reason", "LLM verifier rejected response.")).strip()
        if not is_valid:
            return VerificationResult(False, reason or "LLM verifier rejected response.", 0.0)

        return VerificationResult(True, reason or "LLM verifier approved response.", 1.0)

    @staticmethod
    def _iter_sentences(blocks: Iterable[str]) -> Iterable[str]:
        for block in blocks:
            for sentence in safe_sentence_split(block):
                if sentence:
                    yield sentence
