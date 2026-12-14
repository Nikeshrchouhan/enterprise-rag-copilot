"""Query sanitization, PII/secret redaction, and length bounding."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import re
from typing import Any
import unicodedata

_EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
_BEARER_PATTERN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{6,}")
_API_KEY_PATTERN = re.compile(
    r"\b(?:AIza[0-9A-Za-z_-]{6,}|sk-[A-Za-z0-9_-]{6,})\b"
)


def redact_and_normalize(text: str, max_chars: int = 1000) -> str:
    """Normalize whitespace, strip control chars, redact PII/keys, and truncate."""
    if max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars}")

    normalized = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    stripped_controls = "".join(
        ch
        for ch in normalized
        if ch == " " or not unicodedata.category(ch).startswith("C")
    )
    cleaned = " ".join(stripped_controls.split())
    if not cleaned:
        return ""

    redacted = _EMAIL_PATTERN.sub("[REDACTED_EMAIL]", cleaned)
    redacted = _BEARER_PATTERN.sub("[REDACTED_KEY]", redacted)
    redacted = _API_KEY_PATTERN.sub("[REDACTED_KEY]", redacted)
    return redacted[:max_chars]


def sanitize_query(question: str, max_chars: int = 1000) -> str:
    """Strip control characters, redact emails/API keys, and truncate to ``max_chars``."""
    sanitized = redact_and_normalize(question, max_chars=max_chars)
    if not sanitized:
        raise ValueError("Query must not be empty or whitespace-only")
    return sanitized


def sanitize_chat_history(
    history: Sequence[Mapping[str, Any]] | None,
    *,
    max_turns: int | None = None,
    max_chars: int = 1000,
) -> list[dict[str, str]]:
    """Normalize, redact PII/keys, and drop empty or ``None`` turns from chat history."""
    if not history:
        return []
    turns_slice = history[-max_turns:] if max_turns is not None and max_turns > 0 else history
    sanitized: list[dict[str, str]] = []
    for turn in turns_slice:
        raw_content = turn.get("content")
        content_text = raw_content.strip() if isinstance(raw_content, str) else ""
        cleaned_content = redact_and_normalize(content_text, max_chars=max_chars)
        if not cleaned_content:
            continue
        role = str(turn.get("role") or "user").strip() or "user"
        sanitized.append({"role": role, "content": cleaned_content})
    return sanitized
