from __future__ import annotations

import re
from typing import Iterable, List, Set

STOPWORDS: Set[str] = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of", "and", "or", "for",
    "in", "on", "at", "by", "with", "as", "that", "this", "it", "from", "into", "your", "you",
    "about", "what", "which", "when", "where", "why", "how", "can", "could", "should", "would",
}


TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    """Tokenize text into lowercase alphanumeric tokens."""
    tokens = [tok.lower() for tok in TOKEN_RE.findall(text or "")]
    if not remove_stopwords:
        return tokens
    return [tok for tok in tokens if tok not in STOPWORDS and len(tok) > 1]


def jaccard_overlap(left: Iterable[str], right: Iterable[str]) -> float:
    """Compute Jaccard overlap score between two token sets."""
    left_set = set(left)
    right_set = set(right)
    if not left_set or not right_set:
        return 0.0
    return len(left_set & right_set) / len(left_set | right_set)


def normalize_whitespace(text: str) -> str:
    """Collapse repeated whitespace for stable prompts/outputs."""
    return re.sub(r"\s+", " ", (text or "").strip())


def clamp(value: float, min_value: float, max_value: float) -> float:
    """Clamp float in [min_value, max_value]."""
    return max(min_value, min(max_value, value))


def safe_sentence_split(text: str) -> List[str]:
    """Split text into rough sentences without heavy NLP deps."""
    raw = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    return [part.strip() for part in raw if part.strip()]
