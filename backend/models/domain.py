from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved knowledge chunk with scoring metadata."""

    id: int
    topic: str
    content: str
    semantic_score: float
    keyword_score: float
    overlap_score: float
    final_score: float


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of answer-grounding verification."""

    is_valid: bool
    reason: str
    coverage: float


@dataclass(frozen=True)
class PYQRecord:
    """Parsed PYQ corpus item used for retrieval."""

    id: int
    year: str
    topic: str
    question: str
