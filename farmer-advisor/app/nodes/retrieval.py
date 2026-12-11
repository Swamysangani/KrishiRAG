from __future__ import annotations

import logging
from typing import Any, Dict, List

from app.graph.state import GraphState
from app.retrieval.hybrid import HybridRetriever

logger = logging.getLogger("krishi.nodes.retrieval")

_hybrid_retriever: HybridRetriever | None = None


def get_retriever() -> HybridRetriever:
    global _hybrid_retriever
    if _hybrid_retriever is None:
        _hybrid_retriever = HybridRetriever()
    return _hybrid_retriever


def retrieval_node(state: GraphState) -> Dict[str, Any]:
    """
    Node 3: Retrieval
    Executes hybrid dense+sparse retrieval with cross-encoder reranker.
    Expands each top hit with neighbouring context (prev/next chunks).
    If missing_kb_crop_or_scheme is True, avoids retrieving from incorrect docs.
    """
    logs = list(state.get("trace_logs", []))
    missing_kb = state.get("missing_kb_crop_or_scheme", False)
    crop = state.get("crop")
    scheme = state.get("scheme")
    english_query = state.get("english_query", "")

    if missing_kb:
        logs.append(f"[retrieval] Target crop '{crop}' or scheme '{scheme}' is NOT in indexed KB. Skipping retrieval to prevent halluncination.")
        return {
            "chunks": [],
            "citations": [],
            "retrieval_grade": "not_relevant",
            "trace_logs": logs,
        }

    retriever = get_retriever()
    logs.append(f"[retrieval] Searching hybrid index for: '{english_query}' (crop={crop}, scheme={scheme})")

    results = retriever.search_hybrid(
        query=english_query,
        top_k=3,
        crop=crop,
        scheme=scheme,
    )

    logs.append(f"[retrieval] Retrieved {len(results)} candidate chunks.")

    expanded_chunks: List[Dict[str, Any]] = []
    citations: List[str] = []

    for hit in results:
        chunk_id = hit["id"]
        # Fetch neighbouring context
        expanded = retriever.get_chunk_with_neighbors(chunk_id)
        full_text = expanded.get("expanded_context") or hit["content"]
        citation = hit.get("citation", "")

        score = hit.get("rerank_score", hit.get("cross_score", 0.0))
        expanded_chunks.append({
            "id": chunk_id,
            "content": full_text,
            "main_content": hit["content"],
            "metadata": hit.get("metadata", {}),
            "rerank_score": score,
            "cross_score": score,
            "citation": citation,
        })
        if citation and citation not in citations:
            citations.append(citation)

        meta = hit.get("metadata", {})
        doc_title = meta.get("title", meta.get("filename", "Doc"))
        page_disp = meta.get("page_display", f"Page {meta.get('page_number', 1)}")
        logs.append(f"[retrieval] Hit: {doc_title} | {page_disp} | Rerank Score: {score:.4f}")

    return {
        "chunks": expanded_chunks,
        "citations": citations,
        "trace_logs": logs,
    }
