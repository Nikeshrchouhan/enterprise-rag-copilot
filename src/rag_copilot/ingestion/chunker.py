"""Structure-aware Markdown chunker with heading breadcrumbs and deterministic IDs."""

from __future__ import annotations

from dataclasses import dataclass
import re
from uuid import NAMESPACE_URL, uuid5

_FRONTMATTER_RE = re.compile(r"\A---\r?\n.*?\r?\n---(?:\r?\n|\Z)", re.DOTALL)
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*#*\s*$")
_SEPARATORS = ("\n\n", "\n", ". ", " ")


@dataclass
class TextChunk:
    """Single chunk produced from a parsed document."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    heading_path: str
    content: str


def _split_into_sections(text: str) -> list[tuple[str, str]]:
    """Split Markdown text into (heading_path, body) sections ignoring fenced code."""
    headings: dict[int, str] = {}
    sections: list[tuple[str, str]] = []
    current_lines: list[str] = []
    in_fence = False

    def _current_path() -> str:
        if not headings:
            return "General"
        return " > ".join(headings[lvl] for lvl in sorted(headings))

    def _flush() -> None:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((_current_path(), body))

    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            current_lines.append(line)
            continue

        if not in_fence:
            match = _HEADING_RE.match(line)
            if match:
                _flush()
                current_lines = []
                level = len(match.group(1))
                headings[level] = match.group(2).strip()
                for stale in [lvl for lvl in headings if lvl > level]:
                    del headings[stale]
                continue

        current_lines.append(line)

    _flush()
    return sections


def _split_keeping_separator(text: str, sep: str) -> list[str]:
    """Split text on ``sep`` while keeping separators attached to each segment."""
    parts = text.split(sep)
    segments: list[str] = []
    for idx, part in enumerate(parts):
        suffix = sep if idx < len(parts) - 1 else ""
        segment = part + suffix
        if segment:
            segments.append(segment)
    return segments


def _recursive_segments(text: str, max_len: int, sep_index: int = 0) -> list[str]:
    """Break text into contiguous segments each with ``len <= max_len``."""
    if len(text) <= max_len:
        return [text]

    for idx in range(sep_index, len(_SEPARATORS)):
        sep = _SEPARATORS[idx]
        if sep in text:
            pieces = _split_keeping_separator(text, sep)
            if len(pieces) > 1:
                result: list[str] = []
                for piece in pieces:
                    result.extend(_recursive_segments(piece, max_len, idx + 1))
                return result

    return [text[i : i + max_len] for i in range(0, len(text), max_len)]


def _trim_overlap_tail(text: str, max_overlap: int) -> str:
    """Return a clean trailing overlap slice of up to ``max_overlap`` characters."""
    if max_overlap <= 0 or not text:
        return ""
    if len(text) <= max_overlap:
        return text
    tail = text[-max_overlap:]
    space_idx = tail.find(" ")
    if 0 < space_idx < len(tail) - 1:
        return tail[space_idx + 1 :]
    return tail


def _split_body_with_overlap(body: str, max_len: int, overlap: int) -> list[str]:
    """Split a section body into overlapping chunks bounded by ``max_len``."""
    if len(body) <= max_len:
        return [body]

    segments = _recursive_segments(body, max_len)
    chunks: list[str] = []
    idx = 0
    carry = ""

    while idx < len(segments):
        buf = carry
        while idx < len(segments):
            candidate = buf + segments[idx]
            if len(candidate) <= max_len or not buf:
                buf = candidate
                idx += 1
            else:
                break

        chunk_text = buf.strip()
        if chunk_text:
            chunks.append(chunk_text)

        if idx >= len(segments):
            break

        next_seg_len = len(segments[idx])
        allowed_overlap = min(overlap, max(0, max_len - next_seg_len - 1))
        tail = _trim_overlap_tail(chunk_text, allowed_overlap)
        carry = f"{tail} " if tail else ""

    return chunks


def chunk_markdown(
    doc_id: str,
    text: str,
    max_chars: int = 1800,
    overlap_chars: int = 240,
) -> list[TextChunk]:
    """Split Markdown text into heading-prefixed ``TextChunk`` items."""
    if max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars}")
    if overlap_chars < 0:
        raise ValueError(f"overlap_chars must be non-negative, got {overlap_chars}")
    if overlap_chars >= max_chars:
        raise ValueError(
            f"overlap_chars ({overlap_chars}) must be smaller than max_chars ({max_chars})"
        )

    cleaned = _FRONTMATTER_RE.sub("", text).strip()
    if not cleaned:
        return []

    chunks: list[TextChunk] = []
    chunk_index = 0

    for heading_path, body in _split_into_sections(cleaned):
        prefix = f"[Source: {doc_id} | Section: {heading_path}]\n"
        body_max = max(1, max_chars - len(prefix))
        effective_overlap = min(overlap_chars, max(0, body_max - 1))

        for body_piece in _split_body_with_overlap(body, body_max, effective_overlap):
            chunk_id = str(uuid5(NAMESPACE_URL, f"{doc_id}::{chunk_index}"))
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    chunk_index=chunk_index,
                    heading_path=heading_path,
                    content=f"{prefix}{body_piece}",
                )
            )
            chunk_index += 1

    return chunks
