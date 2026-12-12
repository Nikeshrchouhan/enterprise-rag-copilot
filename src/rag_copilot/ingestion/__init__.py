"""Document parsing, structure-aware chunking, and RBAC metadata resolution."""

from rag_copilot.ingestion.chunker import TextChunk, chunk_markdown
from rag_copilot.ingestion.metadata import resolve_metadata
from rag_copilot.ingestion.parser import DocumentParseError, parse_document

__all__ = [
    "DocumentParseError",
    "TextChunk",
    "chunk_markdown",
    "parse_document",
    "resolve_metadata",
]
