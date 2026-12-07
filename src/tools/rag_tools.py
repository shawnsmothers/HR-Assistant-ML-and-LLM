from __future__ import annotations

from langchain_core.tools import tool

from src.rag.retriever import search_policy


@tool
def search_hr_policy(query: str) -> list[dict]:
    """Search HR policy documents for leave, appraisal, learning, compensation, and remote work guidance."""
    return search_policy(query)
