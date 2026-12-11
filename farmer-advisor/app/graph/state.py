from __future__ import annotations

from typing import Any, Dict, List, Optional
from typing_extensions import TypedDict


class GraphState(TypedDict, total=False):
    """LangGraph Adaptive RAG State Schema."""
    # User Inputs & Query Analysis
    user_query: str
    language: str                 # 'pa', 'hi', 'en'
    english_query: str            # Standardized retrieval query in English
    crop: Optional[str]           # 'wheat', 'mustard', 'gram', 'rice', etc.
    season: Optional[str]         # 'rabi', 'kharif', etc.
    scheme: Optional[str]         # 'pmfby', 'pmkmy', 'pmkisan', etc.
    problem_type: str             # 'disease', 'pest', 'fertilizer', 'sowing', 'scheme', 'weather', 'price', 'greeting', 'off_topic', 'other'

    # Route & Workflow control
    route: str                    # 'chitchat', 'tool_only', 'rag', 'web_fallback', 'clarify'
    retry_count: int              # Loops counter for query re-write (max 2)
    clarification_question: Optional[str]

    # Retrieval & Evidence
    chunks: List[Dict[str, Any]]
    retrieval_grade: str          # 'relevant' or 'not_relevant'
    web_search_results: Optional[str]
    citations: List[str]

    # Generation & Guards
    generation: str
    dose_guard_passed: bool
    dose_guard_attempt: int
    missing_kb_crop_or_scheme: bool

    # Execution Trace / Observability
    trace_logs: List[str]
