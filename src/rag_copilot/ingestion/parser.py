"""Layout-aware document parser converting PDF, Markdown, YAML, and SQL to Markdown."""

from __future__ import annotations

from pathlib import PurePosixPath
import re

import pymupdf
import pymupdf4llm
import yaml


class DocumentParseError(Exception):
    """Raised when a document is empty, corrupt, or cannot be decoded."""


_FRONTMATTER_RE = re.compile(r"\A---\r?\n.*?\r?\n---(?:\r?\n|\Z)", re.DOTALL)
_MODEL_COMMENT_RE = re.compile(r"^\s*--\s*Model:\s*([A-Za-z0-9_.-]+)", re.IGNORECASE | re.MULTILINE)
_CTE_HEADER_RE = re.compile(
    r"^\s*(?:WITH\s+|,\s*)([A-Za-z_][A-Za-z0-9_]*)\s+AS\s*\(",
    re.IGNORECASE,
)
_FINAL_SELECT_RE = re.compile(r"^\s*SELECT\b", re.IGNORECASE)


def _decode_utf8(doc_id: str, raw_bytes: bytes) -> str:
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DocumentParseError(f"Invalid UTF-8 encoding in {doc_id}: {exc}") from exc
    if not text.strip():
        raise DocumentParseError(f"Document {doc_id} is empty or whitespace-only")
    return text.strip()


def _parse_pdf(doc_id: str, raw_bytes: bytes) -> str:
    try:
        with pymupdf.open(stream=raw_bytes, filetype="pdf") as doc:
            markdown = pymupdf4llm.to_markdown(doc)
    except Exception as exc:
        raise DocumentParseError(f"Failed to parse PDF {doc_id}: {exc}") from exc

    if not markdown or not markdown.strip():
        raise DocumentParseError(f"PDF {doc_id} yielded no extractable text")
    return markdown.strip()


def _parse_yaml(doc_id: str, raw_bytes: bytes) -> str:
    text = _decode_utf8(doc_id, raw_bytes)
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise DocumentParseError(f"Invalid YAML in {doc_id}: {exc}") from exc

    if data is None:
        raise DocumentParseError(f"YAML document {doc_id} is empty")

    stem = PurePosixPath(doc_id.replace("\\", "/")).stem
    if isinstance(data, dict) and isinstance(data.get("models"), list):
        sections = [f"# dbt Catalog: {stem}"]
        for idx, model in enumerate(data["models"]):
            if isinstance(model, dict) and model.get("name"):
                model_name = str(model["name"])
            else:
                model_name = f"item_{idx}"
            dumped = yaml.safe_dump(model, sort_keys=False).strip()
            sections.append(f"## Model: {model_name}\n```yaml\n{dumped}\n```")
        return "\n\n".join(sections)

    return f"# YAML: {stem}\n\n## Section: {doc_id}\n```yaml\n{text}\n```"


def _net_paren_delta(line: str) -> int:
    """Count net parentheses on a SQL line outside single-quoted strings and -- comments."""
    delta = 0
    in_single_quote = False
    i = 0
    length = len(line)
    while i < length:
        ch = line[i]
        if in_single_quote:
            if ch == "'" and i + 1 < length and line[i + 1] == "'":
                i += 2
                continue
            if ch == "'":
                in_single_quote = False
        else:
            if ch == "-" and i + 1 < length and line[i + 1] == "-":
                break
            if ch == "'":
                in_single_quote = True
            elif ch == "(":
                delta += 1
            elif ch == ")":
                delta -= 1
        i += 1
    return delta


def _parse_sql(doc_id: str, raw_bytes: bytes) -> str:
    text = _decode_utf8(doc_id, raw_bytes)
    stem = PurePosixPath(doc_id.replace("\\", "/")).stem
    match = _MODEL_COMMENT_RE.search(text)
    model_name = match.group(1) if match else stem

    sections: list[tuple[str, list[str]]] = []
    current_heading = f"## Model: {model_name}"
    current_lines: list[str] = []
    paren_depth = 0
    saw_cte = False

    for line in text.splitlines():
        if paren_depth == 0:
            cte_match = _CTE_HEADER_RE.match(line)
            if cte_match:
                if any(item.strip() for item in current_lines):
                    sections.append((current_heading, current_lines))
                saw_cte = True
                current_heading = f"## CTE: {cte_match.group(1)}"
                current_lines = [line]
                paren_depth += _net_paren_delta(line)
                continue
            if saw_cte and _FINAL_SELECT_RE.match(line):
                if any(item.strip() for item in current_lines):
                    sections.append((current_heading, current_lines))
                current_heading = "## SQL: Final Query"
                current_lines = [line]
                paren_depth += _net_paren_delta(line)
                continue

        current_lines.append(line)
        paren_depth = max(0, paren_depth + _net_paren_delta(line))

    if any(item.strip() for item in current_lines):
        sections.append((current_heading, current_lines))

    rendered = [f"# SQL Model: {model_name}"]
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        rendered.append(f"{heading}\n```sql\n{body}\n```")
    return "\n\n".join(rendered)


def parse_document(doc_id: str, raw_bytes: bytes) -> str:
    """Parse raw document bytes into clean Markdown text.

    Raises:
        DocumentParseError: If ``raw_bytes`` is empty, unreadable, or corrupt.
    """
    if not raw_bytes or not raw_bytes.strip():
        raise DocumentParseError(f"Document {doc_id} is empty or whitespace-only")

    ext = PurePosixPath(doc_id.replace("\\", "/")).suffix.lower()
    if ext == ".pdf":
        return _parse_pdf(doc_id, raw_bytes)
    if ext in {".yml", ".yaml"}:
        return _parse_yaml(doc_id, raw_bytes)
    if ext == ".sql":
        return _parse_sql(doc_id, raw_bytes)
    text = _decode_utf8(doc_id, raw_bytes)
    if ext in {".md", ".markdown"} and not _FRONTMATTER_RE.sub("", text).strip():
        raise DocumentParseError(f"Markdown document {doc_id} has no body content")
    return text
