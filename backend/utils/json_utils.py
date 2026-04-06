from __future__ import annotations

import json
import re
from typing import Any, Dict


JSON_BLOCK_RE = re.compile(r"\{[\s\S]*\}")


class JSONParseError(ValueError):
    """Raised when JSON extraction fails."""


def extract_first_json_object(text: str) -> Dict[str, Any]:
    """Extract and parse the first JSON object from LLM output."""
    payload = (text or "").strip()
    if not payload:
        raise JSONParseError("Empty LLM output")

    try:
        loaded = json.loads(payload)
        if isinstance(loaded, dict):
            return loaded
    except json.JSONDecodeError:
        pass

    match = JSON_BLOCK_RE.search(payload)
    if not match:
        raise JSONParseError("No JSON object found in output")

    snippet = match.group(0)
    try:
        loaded = json.loads(snippet)
    except json.JSONDecodeError as exc:
        raise JSONParseError(f"Invalid JSON object: {exc}") from exc

    if not isinstance(loaded, dict):
        raise JSONParseError("Parsed JSON is not an object")
    return loaded
