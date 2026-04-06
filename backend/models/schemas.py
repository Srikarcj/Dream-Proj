from __future__ import annotations

from enum import Enum
from typing import List

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DifficultyLevel(str, Enum):
    beginner = "beginner"
    gate = "gate"
    advanced = "advanced"


class MCQDifficulty(str, Enum):
    easy = "easy"
    medium = "medium"
    hard = "hard"


class AskRequest(BaseModel):
    """Incoming tutoring request."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=3, max_length=4000)
    level: DifficultyLevel = DifficultyLevel.gate
    user_id: str = Field(min_length=1, max_length=120)


class MCQItem(BaseModel):
    """Generated MCQ item."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=8, max_length=600)
    options: List[str] = Field(min_length=4, max_length=4)
    answer: str = Field(min_length=1, max_length=200)
    explanation: str = Field(min_length=5, max_length=800)
    difficulty: MCQDifficulty


class PYQItem(BaseModel):
    """Past year question item."""

    model_config = ConfigDict(extra="forbid")

    year: str = Field(min_length=2, max_length=20)
    question: str = Field(min_length=8, max_length=1000)
    solution: str = Field(min_length=5, max_length=1200)
    topic: str = Field(min_length=2, max_length=120)


class AskResponse(BaseModel):
    """Strict tutoring response schema returned by /ask."""

    model_config = ConfigDict(extra="forbid")

    simple_explanation: str = Field(min_length=3, max_length=1600)
    technical_definition: str = Field(min_length=3, max_length=2000)
    analogy: str = Field(min_length=3, max_length=1200)
    diagram_explanation: str = Field(min_length=3, max_length=1800)
    mcqs: List[MCQItem] = Field(min_length=3, max_length=3)
    common_mistakes: List[str] = Field(min_length=2, max_length=8)
    pyqs: List[PYQItem] = Field(default_factory=list, max_length=5)
    related_concepts: List[str] = Field(min_length=2, max_length=8)
    follow_up: List[str] = Field(min_length=3, max_length=6)

    @field_validator("follow_up")
    @classmethod
    def ensure_mandatory_followups(cls, value: List[str]) -> List[str]:
        mandatory = [
            "Generate more MCQs",
            "Deep explanation",
            "Practice PYQs",
        ]

        existing = [item.strip() for item in value if item and item.strip()]
        existing_norm = {item.lower() for item in existing}

        for item in mandatory:
            if item.lower() not in existing_norm:
                existing.append(item)
                existing_norm.add(item.lower())

        return existing[:6]


class MCQSubmitRequest(BaseModel):
    """Payload for MCQ attempt tracking."""

    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(min_length=1, max_length=120)
    topic: str = Field(min_length=2, max_length=120)
    is_correct: bool


class MCQSubmitResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    suggestion: str
