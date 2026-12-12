"""Shared retrieval data models."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RetrievedChunk:
    """Retrieved document chunk with RBAC metadata and relevance score."""

    chunk_id: str
    doc_id: str
    content: str
    score: float
    domain: str
    allowed_roles: list[str]
