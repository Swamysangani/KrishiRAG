from __future__ import annotations

import logging
from typing import Any, Dict
from pydantic import BaseModel, Field

from app.graph.state import GraphState
from app.llm.client import get_llm_client

logger = logging.getLogger("krishi.nodes.graders")


class RetrievalGradingSchema(BaseModel):
    is_relevant: bool = Field(
        description="True if the retrieved passages contain substantive information to address the query, False otherwise."
    )
    explanation: str = Field(description="Short rationale for relevance judgment.")


def retrieval_grader_node(state: GraphState) -> Dict[str, Any]:
    """
    Node 4: Retrieval Grader
    Evaluates whether the retrieved chunks are relevant to the query.
    Uses structured output with low reasoning effort.
    """
    logs = list(state.get("trace_logs", []))
    missing_kb = state.get("missing_kb_crop_or_scheme", False)
    chunks = state.get("chunks", [])
    query = state.get("english_query", "")

    if missing_kb:
        logs.append("[grader] Query targets crop/scheme absent from KB -> grade: 'not_relevant'")
        return {"retrieval_grade": "not_relevant", "trace_logs": logs}

    if not chunks:
        logs.append("[grader] No chunks retrieved -> grade: 'not_relevant'")
        return {"retrieval_grade": "not_relevant", "trace_logs": logs}

    # If top cross-encoder score is high (e.g. > 0.35), it is strongly relevant
    top_score = max((c.get("rerank_score", c.get("cross_score", 0.0)) for c in chunks), default=0.0)
    if top_score >= 0.35:
        logs.append(f"[grader] Top cross-encoder score {top_score:.4f} is high -> grade: 'relevant'")
        return {"retrieval_grade": "relevant", "trace_logs": logs}

    # Low reasoning effort structured grading via LLM
    try:
        client = get_llm_client()
        sample_context = "\n---\n".join([c.get("content", c["main_content"])[:2000] for c in chunks[:3]])
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a strict retrieval grader for agricultural advice. "
                    "Determine whether the provided document excerpts contain relevant information to answer the farmer's question."
                ),
            },
            {
                "role": "user",
                "content": f"Farmer Question: {query}\n\nDocument Excerpts:\n{sample_context}",
            },
        ]
        result: RetrievalGradingSchema = client.chat_structured(
            messages=messages,
            response_model=RetrievalGradingSchema,
            role="grading",
            temperature=0.0,
        )
        grade = "relevant" if result.is_relevant else "not_relevant"
        logs.append(f"[grader] LLM graded retrieval as '{grade}'. Reason: {result.explanation}")
        return {"retrieval_grade": grade, "trace_logs": logs}
    except Exception as e:
        logger.warning(f"Grading LLM call failed, falling back to score threshold: {e}")
        grade = "relevant" if top_score > 0.05 else "not_relevant"
        logs.append(f"[grader] Fallback grade: '{grade}' (top_score={top_score:.4f})")
        return {"retrieval_grade": grade, "trace_logs": logs}


class FaithfulnessGradingSchema(BaseModel):
    is_faithful: bool = Field(
        description="True if EVERY factual claim, interval, number, and recommendation in the answer is strictly supported by the retrieved document text. False if there are any hallucinated or ungrounded claims."
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="List of specific claims or numbers not found in the source text"
    )


class UsefulnessGradingSchema(BaseModel):
    is_useful: bool = Field(
        description="True if the response directly addresses the farmer's question with practical, actionable steps. False if vague or unhelpful."
    )
    explanation: str = Field(description="Short rationale.")


def grade_faithfulness(answer: str, context_chunks: list[str]) -> tuple[bool, list[str]]:
    """Verify that every factual claim in the answer is supported by the context."""
    if not answer.strip() or not context_chunks:
        return True, []

    client = get_llm_client()
    context_text = "\n---\n".join(context_chunks)[:2500]
    messages = [
        {
            "role": "system",
            "content": (
                "You are an agricultural advisory auditor. Check if EVERY factual claim, date, interval, and recommendation "
                "in the answer is strictly supported by the provided document text. "
                "If the answer includes any invented numbers or intervals (such as 'every 5-7 days' when absent from text), mark is_faithful=false."
            ),
        },
        {
            "role": "user",
            "content": f"Document Text:\n{context_text}\n\nCandidate Answer:\n{answer}",
        },
    ]
    try:
        res: FaithfulnessGradingSchema = client.chat_structured(
            messages=messages,
            response_model=FaithfulnessGradingSchema,
            role="grading",
            temperature=0.0,
        )
        return res.is_faithful, res.unsupported_claims
    except Exception as e:
        logger.warning(f"Faithfulness grading failed: {e}. Defaulting to True.")
        return True, []


def grade_usefulness(answer: str, user_query: str) -> tuple[bool, str]:
    """Verify that the answer is actionable and useful for the farmer."""
    if not answer.strip():
        return False, "Empty answer"

    client = get_llm_client()
    messages = [
        {
            "role": "system",
            "content": (
                "You are an agricultural advisor supervisor. Check if the provided answer directly and actionably "
                "answers the farmer's inquiry without deflection."
            ),
        },
        {
            "role": "user",
            "content": f"Farmer Question: {user_query}\n\nCandidate Answer:\n{answer}",
        },
    ]
    try:
        res: UsefulnessGradingSchema = client.chat_structured(
            messages=messages,
            response_model=UsefulnessGradingSchema,
            role="grading",
            temperature=0.0,
        )
        return res.is_useful, res.explanation
    except Exception as e:
        logger.warning(f"Usefulness grading failed: {e}. Defaulting to True.")
        return True, "Defaulted"

