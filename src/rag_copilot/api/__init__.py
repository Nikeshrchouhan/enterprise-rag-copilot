"""FastAPI service package for the Enterprise RAG Copilot."""

from rag_copilot.api.main import AppDependencies, app, create_app

__all__ = ["AppDependencies", "app", "create_app"]
