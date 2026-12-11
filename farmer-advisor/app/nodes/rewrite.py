from __future__ import annotations

import logging
from typing import Any, Dict
from pydantic import BaseModel, Field

from app.graph.state import GraphState
from app.llm.client import get_llm_client

logger = logging.getLogger("krishi.nodes.rewrite")


class QueryRewriteSchema(BaseModel):
    improved_query: str = Field(
        description="A rephrased, clearer search query in English optimized for document retrieval."
    )
    rationale: str = Field(description="Explanation of the rewording")


def query_rewrite_node(state: GraphState) -> Dict[str, Any]:
    """
    Node 5: Query Rewrite
    Rephrases the English query to broaden or clarify agricultural terminology.
    Increments retry_count (max 2 loops).
    """
    logs = list(state.get("trace_logs", []))
    current_retry = state.get("retry_count", 0) + 1
    current_query = state.get("english_query", "")
    crop = state.get("crop", "")
    problem = state.get("problem_type", "")

    logs.append(f"[rewrite] Loop {current_retry}/2: Rewriting query '{current_query}'")

    rewritten = current_query
    try:
        client = get_llm_client()
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an agricultural search query optimizer. Rephrase the user query to maximize retrieval "
                    "accuracy in agricultural research and university guides. Return ONLY the JSON schema."
                ),
            },
            {
                "role": "user",
                "content": f"Original query: {current_query}\nTarget crop: {crop}\nTopic: {problem}",
            },
        ]
        res: QueryRewriteSchema = client.chat_structured(
            messages=messages,
            response_model=QueryRewriteSchema,
            role="routing",
            temperature=0.0,
        )
        if res.improved_query.strip():
            rewritten = res.improved_query.strip()
            logs.append(f"[rewrite] Query rephrased to: '{rewritten}' ({res.rationale})")
    except Exception as e:
        logger.warning(f"Query rewrite LLM call failed: {e}. Applying rule-based simplification.")
        # Rule-based fallback: simplify
        parts = [p for p in [crop, problem] if p]
        if parts:
            rewritten = " ".join(parts) + " management"
        logs.append(f"[rewrite] Rule-based rewrite: '{rewritten}'")

    return {
        "english_query": rewritten,
        "retry_count": current_retry,
        "trace_logs": logs,
    }
