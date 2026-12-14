"""Grounded Gemini answer generator with query rewriting and 429 fallback."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging
import time
from typing import TYPE_CHECKING, Any, ClassVar

from rag_copilot.ingestion.embeddings import _is_rate_limit_error
from rag_copilot.retrieval.models import RetrievedChunk
from rag_copilot.retrieval.sanitizer import sanitize_chat_history

if TYPE_CHECKING:
    from rag_copilot.config import Settings

logger = logging.getLogger(__name__)

_SYSTEM_INSTRUCTION = (
    "You are NovaCart's Enterprise Data Catalog & Incident Copilot. "
    "Answer the user's question strictly and exclusively using the provided context excerpts. "
    "Cite every claim inline using the exact document identifier in square brackets, e.g. [doc_id]. "
    "Do not invent table names, metrics, commands, or policies not present in the context. "
    "If the context does not contain enough information, explicitly state what is missing."
)

_REWRITE_SYSTEM_INSTRUCTION = (
    "Rewrite follow-up questions into standalone enterprise search queries "
    "preserving all technical identifiers, table names, incident IDs, and constraints. "
    "Return only the rewritten query text without answering it."
)


@dataclass
class GenerationResult:
    """Result returned by ``GroundedGenerator.generate``."""

    answer: str
    citations: list[str]
    fallback_used: bool
    llm_ms: int


def _deduplicate_citations(chunks: Sequence[RetrievedChunk]) -> list[str]:
    """Return ordered, deduplicated ``doc_id`` citations from retrieved chunks."""
    return list(dict.fromkeys(chunk.doc_id for chunk in chunks if chunk.doc_id))


def _format_context_prompt(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    """Format grounded context blocks and the user question for Gemini."""
    sections = [
        (
            f"[{idx}] doc_id: {chunk.doc_id} "
            f"(domain: {chunk.domain}, score: {chunk.score:.3f})\n"
            f"{chunk.content}"
        )
        for idx, chunk in enumerate(chunks, start=1)
    ]
    joined_context = "\n\n---\n\n".join(sections)
    return (
        f"Context Excerpts:\n{joined_context}\n\n"
        f"Question: {question}\n\n"
        "Provide a concise, accurate answer grounded strictly in the excerpts above with [doc_id] citations."
    )


def _format_fallback_answer(chunks: Sequence[RetrievedChunk]) -> str:
    """Format top retrieved chunks into a deterministic summary when Gemini is rate-limited."""
    top_chunks = list(chunks[:5])
    lines = [
        "Gemini is temporarily rate-limited (HTTP 429). "
        "Showing the top retrieved evidence excerpts with citations:"
    ]
    for idx, chunk in enumerate(top_chunks, start=1):
        lines.append(f"\n{idx}. [{chunk.doc_id}] (score={chunk.score:.3f})\n{chunk.content}")
    return "\n".join(lines)


class GroundedGenerator:
    """Grounded answer generator and conversational rewriter backed by Gemini."""

    REFUSAL_ANSWER: ClassVar[str] = (
        "I cannot answer this question because no authorized or sufficiently "
        "relevant documents were found in the retrieved context."
    )

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        max_retries: int = 3,
        client: Any = None,
    ) -> None:
        if max_retries < 0:
            raise ValueError(f"max_retries must be non-negative, got {max_retries}")
        self.api_key = api_key
        self.model = model
        self.max_retries = max_retries
        self._client = client

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        client: Any = None,
    ) -> GroundedGenerator:
        """Construct a ``GroundedGenerator`` from application ``Settings``."""
        return cls(
            api_key=settings.gemini_api_key,
            model=settings.gemini_llm_model,
            client=client,
        )

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _call_model(self, prompt: str, system_instruction: str) -> str:
        from google.genai import types

        client = self._get_client()
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.1,
        )
        response = client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=config,
        )
        text = getattr(response, "text", None)
        return str(text).strip() if text is not None else ""

    def rewrite_if_needed(
        self,
        question: str,
        history: Sequence[Mapping[str, Any]] | None = None,
    ) -> str:
        """Rewrite a follow-up question into a standalone query when history is present."""
        if not history:
            return question

        sanitized_turns = sanitize_chat_history(history, max_turns=6)
        turns = [f"{turn['role']}: {turn['content']}" for turn in sanitized_turns]
        if not turns:
            return question

        prompt = (
            "Conversation History:\n"
            + "\n".join(turns)
            + f"\n\nFollow-up Question: {question}\n\n"
            + "Rewrite the follow-up question as a standalone search query:"
        )
        try:
            rewritten = self._call_model(prompt, _REWRITE_SYSTEM_INSTRUCTION)
            return rewritten or question
        except Exception as exc:
            logger.warning("Query rewrite failed; using original question: %s", exc)
            return question

    def generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
    ) -> GenerationResult:
        """Generate a grounded answer from ``chunks``, refusing empty context and falling back on 429."""
        if not chunks:
            return GenerationResult(
                answer=self.REFUSAL_ANSWER,
                citations=[],
                fallback_used=False,
                llm_ms=0,
            )

        t_start = time.perf_counter()
        prompt = _format_context_prompt(question, chunks)

        for attempt in range(self.max_retries + 1):
            try:
                answer = self._call_model(prompt, _SYSTEM_INSTRUCTION)
                llm_ms = int((time.perf_counter() - t_start) * 1000)
                if not answer:
                    top_chunks = chunks[:5]
                    return GenerationResult(
                        answer=_format_fallback_answer(top_chunks),
                        citations=_deduplicate_citations(top_chunks),
                        fallback_used=True,
                        llm_ms=llm_ms,
                    )
                return GenerationResult(
                    answer=answer,
                    citations=_deduplicate_citations(chunks),
                    fallback_used=False,
                    llm_ms=llm_ms,
                )
            except Exception as exc:
                if _is_rate_limit_error(exc):
                    if attempt < self.max_retries:
                        time.sleep(2**attempt)
                        continue
                    llm_ms = int((time.perf_counter() - t_start) * 1000)
                    top_chunks = chunks[:5]
                    return GenerationResult(
                        answer=_format_fallback_answer(top_chunks),
                        citations=_deduplicate_citations(top_chunks),
                        fallback_used=True,
                        llm_ms=llm_ms,
                    )
                raise

        raise RuntimeError("Unreachable retry loop exit")
