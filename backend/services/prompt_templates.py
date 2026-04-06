from __future__ import annotations

import json
from typing import List

from backend.models.domain import RetrievedChunk
from backend.models.schemas import DifficultyLevel
from backend.utils.text import normalize_whitespace


def _level_guidance(level: DifficultyLevel) -> str:
    if level == DifficultyLevel.beginner:
        return (
            "Use simple language with minimal jargon. Explain terms briefly and avoid heavy mathematics. "
            "MCQs should be straightforward and confidence-building."
        )
    if level == DifficultyLevel.gate:
        return (
            "Use exam-focused definitions and standard GATE terminology. "
            "Include subtle distractors in MCQs similar to PYQ style."
        )
    return (
        "Use advanced depth, edge cases, and conceptual contrast between similar OS ideas. "
        "The final MCQ should be conceptually tricky."
    )


def build_teaching_prompt(
    question: str,
    level: DifficultyLevel,
    context_chunks: List[RetrievedChunk],
) -> str:
    """Build strict JSON prompt for teaching-mode generation."""
    serialized_context = []
    for idx, chunk in enumerate(context_chunks, start=1):
        serialized_context.append(
            {
                "context_rank": idx,
                "chunk_id": chunk.id,
                "topic": chunk.topic,
                "score": round(chunk.final_score, 4),
                "content": normalize_whitespace(chunk.content)[:1000],
            }
        )

    schema = {
        "simple_explanation": "2-3 lines for quick intuition",
        "technical_definition": "GATE-grade precise definition",
        "analogy": "real-world analogy tied to concept",
        "diagram_explanation": "textual diagram flow",
        "mcqs": [
            {
                "question": "",
                "options": ["option A", "option B", "option C", "option D"],
                "answer": "A",
                "explanation": "",
                "difficulty": "easy",
            },
            {
                "question": "",
                "options": ["option A", "option B", "option C", "option D"],
                "answer": "B",
                "explanation": "",
                "difficulty": "easy",
            },
            {
                "question": "",
                "options": ["option A", "option B", "option C", "option D"],
                "answer": "C",
                "explanation": "",
                "difficulty": "hard",
            },
        ],
        "common_mistakes": ["", ""],
    }

    return (
        "You are an AI Professor for GATE Operating Systems.\n"
        "Hard rules:\n"
        "1) Use only CONTEXT facts. If missing, explicitly say the context is insufficient.\n"
        "2) Output only one valid JSON object (no markdown, no prose outside JSON).\n"
        "3) Keep concise but technically accurate.\n"
        "4) Follow teaching structure exactly: simple_explanation, technical_definition, analogy, diagram_explanation, mcqs, common_mistakes.\n"
        "5) MCQs: exactly 3 items with 4 options each. First two easy. Third tricky/GATE-level.\n"
        "6) MCQ answer must be one of A/B/C/D only.\n"
        f"7) Difficulty profile: {level.value}. Guidance: {_level_guidance(level)}\n"
        "8) Do not hallucinate equations, facts, or PYQ details absent from context.\n\n"
        f"QUESTION:\n{question.strip()}\n\n"
        f"CONTEXT:\n{json.dumps(serialized_context, ensure_ascii=False, indent=2)}\n\n"
        f"OUTPUT_SCHEMA:\n{json.dumps(schema, ensure_ascii=False, indent=2)}"
    )


def build_verification_regen_prompt(
    question: str,
    level: DifficultyLevel,
    context_chunks: List[RetrievedChunk],
    rejection_reason: str,
) -> str:
    """Prompt for strict regeneration after failed verification."""
    context_text = "\n\n".join(
        f"[{chunk.topic}] {normalize_whitespace(chunk.content)[:700]}" for chunk in context_chunks
    )
    return (
        "Regenerate the tutoring answer as strict JSON only.\n"
        f"Previous answer was rejected: {rejection_reason}\n"
        "Constraints:\n"
        "- Ground every factual sentence in the context below\n"
        "- Exactly these keys: simple_explanation, technical_definition, analogy, diagram_explanation, mcqs, common_mistakes\n"
        "- Exactly 3 MCQs with 4 options each and answer letter A/B/C/D\n"
        f"- Student level: {level.value}\n\n"
        f"Question: {question.strip()}\n\n"
        f"Context:\n{context_text}"
    )


def build_pyq_solution_prompt(
    pyq_question: str,
    pyq_topic: str,
    context_chunks: List[RetrievedChunk],
) -> str:
    """Build prompt for concise PYQ solution generation."""
    context_text = "\n\n".join(
        f"[{chunk.topic}] {normalize_whitespace(chunk.content)[:500]}" for chunk in context_chunks[:4]
    )

    return (
        "Solve the following GATE Operating Systems PYQ concisely.\n"
        "Use only the context facts. If context is weak, explicitly mention the limitation but still provide best-effort reasoning.\n"
        "Return plain text in 4-6 lines with final conclusion.\n\n"
        f"PYQ Topic: {pyq_topic}\n"
        f"PYQ Question: {pyq_question}\n\n"
        f"Context:\n{context_text}"
    )


def build_verification_prompt(answer_payload: dict, context_chunks: List[RetrievedChunk]) -> str:
    """Build optional second-pass LLM verification prompt."""
    context_text = "\n\n".join(
        f"[{chunk.topic}] {normalize_whitespace(chunk.content)[:450]}" for chunk in context_chunks[:5]
    )

    return (
        "Check if the answer JSON is fully grounded in context.\n"
        "Return strict JSON: {\"is_valid\": true/false, \"reason\": \"...\"}.\n"
        "Mark invalid if any factual claim is unsupported by context.\n\n"
        f"CONTEXT:\n{context_text}\n\n"
        f"ANSWER_JSON:\n{json.dumps(answer_payload, ensure_ascii=False)}"
    )
