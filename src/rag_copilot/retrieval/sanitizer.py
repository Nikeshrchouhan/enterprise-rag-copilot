"""Query sanitization, PII/secret redaction, and length bounding."""

from __future__ import annotations

import re
import unicodedata

_EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
_BEARER_PATTERN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{6,}")
_API_KEY_PATTERN = re.compile(
    r"\b(?:AIza[0-9A-Za-z_-]{6,}|sk-[A-Za-z0-9_-]{6,})\b"
)


def sanitize_query(question: str, max_chars: int = 1000) -> str:
    """Strip control characters, redact emails/API keys, and truncate to ``max_chars``."""
    if max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars}")

    stripped_controls = "".join(
        ch
        for ch in question
        if ch == " " or not unicodedata.category(ch).startswith("C")
    )
    cleaned = stripped_controls.strip()
    if not cleaned:
        raise ValueError("Query must not be empty or whitespace-only")

    redacted = _EMAIL_PATTERN.sub("[REDACTED_EMAIL]", cleaned)
    redacted = _BEARER_PATTERN.sub("[REDACTED_KEY]", redacted)
    redacted = _API_KEY_PATTERN.sub("[REDACTED_KEY]", redacted)
    return redacted[:max_chars]
