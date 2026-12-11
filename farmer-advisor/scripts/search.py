#!/usr/bin/env python3
"""
CLI Hybrid Search Tool for Farmer Advisory System (KrishiRAG).
Demonstrates hybrid dense vector (ChromaDB) + sparse keyword (BM25) + RRF + Cross-Encoder Reranking.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval.hybrid import HybridRetriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main():
    parser = argparse.ArgumentParser(description="Query the hybrid agricultural knowledge base.")
    parser.add_argument("query", type=str, help="Search query in English, Hindi, or Punjabi")
    parser.add_argument("--crop", type=str, default=None, help="Filter by crop (e.g. wheat, gram)")
    parser.add_argument("--scheme", type=str, default=None, help="Filter by scheme (e.g. pmfby, pmkmy)")
    parser.add_argument("--top-k", type=int, default=3, help="Number of retrieved results (default: 3)")
    parser.add_argument("--no-rerank", action="store_true", help="Disable cross-encoder reranking")
    args = parser.parse_args()

    retriever = HybridRetriever(enable_reranker=not args.no_rerank)
    where_filter = {}
    if args.crop:
        where_filter["crop"] = args.crop.lower()
    if args.scheme:
        where_filter["scheme"] = args.scheme.lower()

    print("\n" + "=" * 80)
    print(f"SEARCH QUERY: {args.query}")
    if where_filter:
        print(f"METADATA FILTER: {where_filter}")
    print(f"CROSS-ENCODER RERANKER: {'Disabled' if args.no_rerank else 'Enabled (BAAI/bge-reranker-v2-m3)'}")
    print("=" * 80)

    results = retriever.search_hybrid(
        query=args.query,
        top_k=args.top_k,
        where_filter=where_filter or None,
        rerank=not args.no_rerank,
    )

    if not results:
        print("\nNo matching documents found in knowledge base (Relevance gate: 0 hits).")
        return

    for idx, hit in enumerate(results, 1):
        meta = hit["metadata"]
        cross_score = hit.get("cross_score")
        score_str = f"Cross-Encoder Score: {cross_score:.6f}" if cross_score is not None else f"RRF Score: {hit.get('rrf_score')}"
        print(f"\n[RANK #{idx}] Citation: {hit['citation']}")
        print(f"  Score: {score_str} | RRF Score: {hit.get('rrf_score')} | Dense Rank: {hit.get('dense_rank')} | BM25 Rank: {hit.get('sparse_rank')}")
        print(f"  Section Path : {meta.get('section', 'N/A')}")
        print(f"  Crop / Season: {meta.get('crop')} / {meta.get('season')} | Scheme: {meta.get('scheme')}")
        print("-" * 80)
        lines = hit["content"].split("\n")
        for line in lines:
            print(f"  {line}")
        print("-" * 80)

    print("\n=== End of Search Results ===\n")


if __name__ == "__main__":
    main()
