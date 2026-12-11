from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple
from sentence_transformers import CrossEncoder

logger = logging.getLogger("krishi.retrieval.reranker")


class LocalCrossEncoderReranker:
    """
    Local Cross-Encoder Reranker using BAAI/bge-reranker-v2-m3.
    Operates strictly offline with local_files_only=True.
    Measures latency per rerank execution.
    """

    _instance: Optional[LocalCrossEncoderReranker] = None

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        self.model_name = model_name
        logger.info(f"Loading local CrossEncoder reranker: {model_name}...")
        self.model = CrossEncoder(model_name, local_files_only=True)
        logger.info(f"Loaded CrossEncoder reranker '{model_name}'.")

    @classmethod
    def get_instance(cls, model_name: str = "BAAI/bge-reranker-v2-m3") -> LocalCrossEncoderReranker:
        if cls._instance is None:
            cls._instance = cls(model_name=model_name)
        return cls._instance

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """
        Rerank candidate chunks using the cross-encoder with timing instrumentation.
        """
        if not candidates:
            return []

        start_t = time.perf_counter()
        pairs: List[Tuple[str, str]] = [(query, c["content"]) for c in candidates]
        scores = self.model.predict(pairs)
        duration_ms = (time.perf_counter() - start_t) * 1000.0

        for candidate, score in zip(candidates, scores):
            candidate["cross_score"] = float(score)
            candidate["rerank_score"] = float(score)

        reranked = sorted(candidates, key=lambda x: x["cross_score"], reverse=True)
        logger.info(
            f"Cross-encoder reranked {len(candidates)} candidates in {duration_ms:.1f}ms "
            f"({duration_ms / max(len(candidates), 1):.1f}ms/cand) | Top score: {reranked[0]['cross_score']:.4f}"
        )
        for r in reranked:
            r["rerank_latency_ms"] = round(duration_ms, 2)

        return reranked[:top_k]
