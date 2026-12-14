"""Automated evaluation harness and golden dataset for Enterprise RAG Copilot."""

from eval.run_eval import compute_retrieval_metrics, run_both_modes, run_evaluation

__all__ = [
    "compute_retrieval_metrics",
    "run_both_modes",
    "run_evaluation",
]
