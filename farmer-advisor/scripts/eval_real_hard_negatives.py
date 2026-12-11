from __future__ import annotations

import sys
from pathlib import Path

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.retrieval.hybrid import HybridRetriever


def eval_real_negatives():
    print("=" * 95)
    print("REAL RETRIEVAL RUNS THROUGH CHROMADB + BM25 + CROSS-ENCODER RERANKER")
    print("=" * 95)

    retriever = HybridRetriever()

    test_queries = [
        ("paddy transplanting", "rice"),
        ("cotton whitefly", "cotton"),
        ("sugarcane price", "sugarcane"),
        ("PM-KISAN instalment date", None),
    ]

    for q, crop_flag in test_queries:
        print(f"\nQUERY: '{q}' (Target crop filter: {crop_flag})")
        print("-" * 95)

        # 1. Run without crop filter (pure hybrid search through corpus to see highest scoring chunk)
        raw_hits = retriever.search_hybrid(query=q, top_k=1, crop=None, rerank=True)
        if raw_hits:
            hit = raw_hits[0]
            meta = hit.get("metadata", {})
            title = meta.get("title", meta.get("filename", "Doc"))
            page_disp = meta.get("page_display", f"Page {meta.get('page_number', 1)}")
            score = hit.get("rerank_score", hit.get("cross_score", 0.0))
            snippet = hit.get("content", "")[:200].replace("\n", " ")
            print(f"Top Unfiltered Raw Hit : [{title}, {page_disp}]")
            print(f"Cross-Encoder Score    : {score:.6f}")
            print(f"Content Snippet        : \"{snippet}...\"")
        else:
            print("Top Unfiltered Raw Hit : None (Score < 0.58 dense similarity relevance gate)")

        # 2. Run with query analysis metadata filter (crop/scheme isolation)
        isolated_hits = retriever.search_hybrid(query=q, top_k=1, crop=crop_flag, rerank=True)
        print(f"Filtered (Isolation)   : {len(isolated_hits)} hits returned")
        status = "PASSED (0 hits / Suppressed by isolation)" if len(isolated_hits) == 0 else "FAILED"
        print(f"Isolation Guard Status : {status}")

    print("\n" + "=" * 95)


if __name__ == "__main__":
    eval_real_negatives()
