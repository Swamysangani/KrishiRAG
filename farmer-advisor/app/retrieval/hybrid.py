from __future__ import annotations

import logging
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
import chromadb
from chromadb.config import Settings as ChromaSettings
from rank_bm25 import BM25Okapi

from app.config import settings
from app.retrieval.embeddings import get_embedder
from app.retrieval.reranker import LocalCrossEncoderReranker

logger = logging.getLogger("krishi.retrieval.hybrid")

# Multilingual stopwords across English, Hindi, and Punjabi
INDIC_MULTILINGUAL_STOPWORDS: Set[str] = {
    # English
    "a", "an", "the", "in", "on", "at", "for", "to", "of", "and", "or", "is", "are", "was",
    "were", "be", "been", "by", "how", "what", "which", "who", "whom", "this", "that", "these",
    "those", "from", "with", "as", "it", "its", "can", "could", "should", "would", "do", "does",
    "did", "have", "has", "had", "about", "into", "through", "during", "before", "after",
    # Hindi
    "का", "की", "के", "में", "से", "पर", "को", "और", "है", "हैं", "था", "थी", "थे", "होता",
    "होती", "होते", "किया", "गया", "गई", "गए", "करें", "कैसे", "क्या", "यह", "वह", "इस", "उस",
    "लिए", "तक", "ने", "भी", "तो", "ही", "या", "वाले", "वाली", "सकता", "सकती", "सकते",
    # Punjabi
    "ਦਾ", "ਦੀ", "ਦੇ", "ਦੀਆਂ", "ਵਿੱਚ", "ਤੋਂ", "ਤੇ", "ਨੂੰ", "ਅਤੇ", "ਹੈ", "ਹਨ", "ਸੀ", "ਸਨ",
    "ਕਰੋ", "ਕਿਵੇਂ", "ਕੀ", "ਇਹ", "ਉਹ", "ਇਸ", "ਉਸ", "ਲਈ", "ਤੱਕ", "ਨੇ", "ਵੀ", "ਹੀ", "ਜਾਂ",
    "ਵਾਲੇ", "ਵਾਲੀ", "ਸਕਦਾ", "ਸਕਦੀ", "ਸਕਦੇ", "ਬਾਰੇ",
}


def tokenize_multilingual(text: str) -> List[str]:
    """Tokenize English, Hindi, and Punjabi text, preserving Indic vowel matras."""
    tokens = re.findall(r"[\w\u0900-\u097F\u0A00-\u0A7F]+", text.lower())
    return tokens if tokens else text.lower().split()


def filter_substantive_tokens(tokens: List[str]) -> List[str]:
    """Filter out stopwords to retain only substantive topical content words."""
    return [t for t in tokens if t not in INDIC_MULTILINGUAL_STOPWORDS and len(t) > 1]


def detect_query_scheme(query: str) -> Optional[str]:
    """Extract scheme intent from query text."""
    q_lower = query.lower()
    if "pm-kisan" in q_lower or "pmkisan" in q_lower or "samman nidhi" in q_lower:
        return "pmkisan"
    if "pmfby" in q_lower or "fasal bima" in q_lower:
        return "pmfby"
    if "pm-kmy" in q_lower or "pmkmy" in q_lower or "maan dhan" in q_lower:
        return "pmkmy"
    if "wbcis" in q_lower or "weather based" in q_lower:
        return "wbcis"
    if "aif" in q_lower or "infrastructure fund" in q_lower:
        return "aif"
    if "kcc" in q_lower or "kisan credit card" in q_lower:
        return "kcc"
    return None


def dedupe_candidates(candidates: List[Dict[str, Any]], similarity_threshold: float = 0.85) -> List[Dict[str, Any]]:
    """Deduplicate near-identical candidate chunks based on substantive token overlap."""
    unique_candidates: List[Dict[str, Any]] = []
    seen_token_sets: List[Set[str]] = []

    for cand in candidates:
        tokens = set(filter_substantive_tokens(tokenize_multilingual(cand["content"])))
        if not tokens:
            unique_candidates.append(cand)
            continue

        is_duplicate = False
        for seen in seen_token_sets:
            intersection = len(tokens.intersection(seen))
            union = len(tokens.union(seen))
            jaccard = intersection / max(union, 1)
            if jaccard >= similarity_threshold:
                is_duplicate = True
                break

        if not is_duplicate:
            unique_candidates.append(cand)
            seen_token_sets.append(tokens)

    return unique_candidates


class HybridRetriever:
    """
    Production Hybrid Retriever:
    1. Local dense vector retrieval via ChromaDB (cosine space with multilingual-e5-small)
    2. Local sparse keyword retrieval via BM25 (rank_bm25 with Indic stopword filtering)
    3. Reciprocal Rank Fusion (RRF)
    4. Local Cross-Encoder Reranker (BAAI/bge-reranker-v2-m3 with latency instrumentation)
    5. Calibrated relevance threshold: out-of-domain queries return []
    6. Scheme & Crop isolation: queries retrieve ONLY matching scheme / crop documents
    7. Superseded document exclusion (WBCIS 2016 excluded by default)
    8. Dual page citation formatting (Printed Page + PDF Page)
    9. Linked neighbouring context retrieval (prev/next chunk expansion).
    """

    def __init__(
        self,
        chroma_dir: Optional[Path] = None,
        bm25_path: Optional[Path] = None,
        enable_reranker: bool = True,
    ):
        self.chroma_dir = chroma_dir or settings.chroma_dir
        self.bm25_path = bm25_path or (settings.processed_data_dir / "bm25_index.pkl")
        self.embedder = get_embedder()
        self.enable_reranker = enable_reranker

        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_client = chromadb.PersistentClient(
            path=str(self.chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.chroma_client.get_or_create_collection(
            name="krishi_documents",
            metadata={"hnsw:space": "cosine"},
        )

        self.bm25: Optional[BM25Okapi] = None
        self.bm25_corpus: List[Dict[str, Any]] = []
        self._load_bm25()

        self._reranker: Optional[LocalCrossEncoderReranker] = None

    def _get_reranker(self) -> LocalCrossEncoderReranker:
        if self._reranker is None:
            self._reranker = LocalCrossEncoderReranker.get_instance()
        return self._reranker

    def _load_bm25(self):
        if self.bm25_path.exists():
            try:
                with open(self.bm25_path, "rb") as f:
                    data = pickle.load(f)
                    self.bm25 = data["bm25"]
                    self.bm25_corpus = data["corpus"]
                logger.info(f"Loaded BM25 index with {len(self.bm25_corpus)} documents.")
            except Exception as e:
                logger.warning(f"Could not load BM25 index from {self.bm25_path}: {e}")
        else:
            logger.info("BM25 index not found on disk. Run ingest.py to generate it.")

    def search_dense(
        self,
        query: str,
        top_k: int = 15,
        where_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Vector search via ChromaDB using local E5 embeddings with query prefix."""
        query_vec = self.embedder.embed_query(query)
        kwargs: Dict[str, Any] = {
            "query_embeddings": [query_vec],
            "n_results": top_k,
        }
        if where_filter:
            kwargs["where"] = where_filter

        results = self.collection.query(**kwargs)
        dense_hits = []
        if results and results["documents"] and results["documents"][0]:
            docs = results["documents"][0]
            metas = results["metadatas"][0] if results["metadatas"] else [{}] * len(docs)
            ids = results["ids"][0] if results["ids"] else [""] * len(docs)
            distances = results["distances"][0] if results.get("distances") else [0.0] * len(docs)

            for i, (doc, meta, doc_id, dist) in enumerate(zip(docs, metas, ids, distances)):
                dense_hits.append({
                    "id": doc_id,
                    "content": doc,
                    "metadata": meta,
                    "dense_rank": i + 1,
                    "dense_distance": dist,
                })
        return dense_hits

    def search_sparse(
        self,
        query: str,
        top_k: int = 15,
        where_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Keyword search via BM25 with Indic stopword filtering."""
        if not self.bm25 or not self.bm25_corpus:
            return []

        tokens = tokenize_multilingual(query)
        substantive_tokens = filter_substantive_tokens(tokens)
        if not substantive_tokens:
            return []

        scores = self.bm25.get_scores(substantive_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        sparse_hits = []
        rank = 1
        for idx in ranked_indices:
            score = scores[idx]
            if score <= 0.0:
                break
            item = self.bm25_corpus[idx]

            # Enforce metadata filter
            if where_filter:
                match = all(item["metadata"].get(k) == v for k, v in where_filter.items())
                if not match:
                    continue

            # Substantive match check
            item_tokens = set(tokenize_multilingual(item["content"]))
            has_substantive_match = any(t in item_tokens for t in substantive_tokens)
            if not has_substantive_match:
                continue

            sparse_hits.append({
                "id": item["id"],
                "content": item["content"],
                "metadata": item["metadata"],
                "sparse_rank": rank,
                "sparse_score": float(score),
            })
            rank += 1
            if len(sparse_hits) >= top_k:
                break

        return sparse_hits

    def search_hybrid(
        self,
        query: str,
        top_k: int = 3,
        crop: Optional[str] = None,
        scheme: Optional[str] = None,
        where_filter: Optional[Dict[str, Any]] = None,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
        rrf_k: int = 60,
        min_dense_similarity: float = 0.58,
        include_superseded: bool = False,
        rerank: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Execute Hybrid Search combining Dense + Sparse via RRF followed by Cross-Encoder Reranking.
        Enforces crop & scheme isolation, superseded document exclusions, and deduplication.
        """
        filter_dict = dict(where_filter) if where_filter else {}

        # 1. Scheme isolation
        target_scheme = scheme or detect_query_scheme(query)
        if target_scheme:
            filter_dict["scheme"] = target_scheme

        # 2. Crop filter from query analysis
        if crop:
            filter_dict["crop"] = crop.lower()

        dense_hits = self.search_dense(query, top_k=top_k * 5, where_filter=filter_dict or None)
        sparse_hits = self.search_sparse(query, top_k=top_k * 5, where_filter=filter_dict or None)

        # 3. Exclude superseded documents unless explicitly requested
        if not include_superseded:
            dense_hits = [d for d in dense_hits if d["metadata"].get("status") != "superseded"]
            sparse_hits = [s for s in sparse_hits if s["metadata"].get("status") != "superseded"]

        # 4. Relevance gate
        valid_dense_hits = []
        for d in dense_hits:
            dist = d.get("dense_distance", 1.0)
            sim = 1.0 - dist
            d["similarity"] = sim
            if sim >= min_dense_similarity:
                valid_dense_hits.append(d)

        if not sparse_hits and not valid_dense_hits:
            logger.info(f"Relevance gate: query '{query[:40]}' is out-of-domain or no matching document. Returning 0 hits.")
            return []

        rrf_scores: Dict[str, float] = {}
        doc_store: Dict[str, Dict[str, Any]] = {}

        for item in valid_dense_hits:
            doc_id = item["id"]
            rank = item["dense_rank"]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (dense_weight / (rrf_k + rank))
            doc_store[doc_id] = {
                "id": doc_id,
                "content": item["content"],
                "metadata": item["metadata"],
                "dense_rank": rank,
                "sparse_rank": None,
                "similarity": item.get("similarity", 0.0),
            }

        for item in sparse_hits:
            doc_id = item["id"]
            rank = item["sparse_rank"]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (sparse_weight / (rrf_k + rank))
            if doc_id not in doc_store:
                doc_store[doc_id] = {
                    "id": doc_id,
                    "content": item["content"],
                    "metadata": item["metadata"],
                    "dense_rank": None,
                    "sparse_rank": rank,
                    "similarity": 0.0,
                }
            else:
                doc_store[doc_id]["sparse_rank"] = rank

        sorted_doc_ids = sorted(rrf_scores.keys(), key=lambda did: rrf_scores[did], reverse=True)

        raw_candidates = []
        for did in sorted_doc_ids:
            score = round(rrf_scores[did], 6)
            entry = doc_store[did]

            has_sparse = entry["sparse_rank"] is not None
            has_strong_dense = entry["similarity"] >= min_dense_similarity
            if not (has_sparse or has_strong_dense):
                continue

            meta = entry["metadata"]
            doc_name = meta.get("title") or meta.get("filename") or "PAU Guide"
            page_display = meta.get("page_display") or f"Page {meta.get('page_number', 1)}"
            citation = f"[{doc_name}, {page_display}]"

            entry["rrf_score"] = score
            entry["citation"] = citation
            raw_candidates.append(entry)

        # 5. Deduplicate near-identical chunks
        candidates = dedupe_candidates(raw_candidates, similarity_threshold=0.85)

        if not candidates:
            return []

        # 6. Cross-Encoder Reranker
        if rerank and self.enable_reranker:
            try:
                reranker = self._get_reranker()
                final_results = reranker.rerank(query=query, candidates=candidates[:top_k * 4], top_k=top_k)
                return final_results
            except Exception as e:
                logger.warning(f"Cross-encoder reranking failed, falling back to RRF: {e}")
                return candidates[:top_k]

        return candidates[:top_k]

    def get_chunk_with_neighbors(self, chunk_id: str, window: int = 1) -> Dict[str, Any]:
        """Fetch chunk along with neighbouring chunks (prev/next) for expanded context."""
        res = self.collection.get(ids=[chunk_id], include=["documents", "metadatas"])
        if not res or not res["ids"]:
            return {}

        center_content = res["documents"][0]
        meta = res["metadatas"][0]
        prev_id = meta.get("prev_chunk_id")
        next_id = meta.get("next_chunk_id")

        prev_text = ""
        if prev_id:
            p_res = self.collection.get(ids=[prev_id], include=["documents"])
            if p_res and p_res["documents"]:
                prev_text = p_res["documents"][0]

        next_text = ""
        if next_id:
            n_res = self.collection.get(ids=[next_id], include=["documents"])
            if n_res and n_res["documents"]:
                next_text = n_res["documents"][0]

        expanded_context_parts = []
        if prev_text:
            expanded_context_parts.append(f"[Preceding Context (Chunk {prev_id})]\n{prev_text}")
        expanded_context_parts.append(f"[Main Passage (Chunk {chunk_id})]\n{center_content}")
        if next_text:
            expanded_context_parts.append(f"[Succeeding Context (Chunk {next_id})]\n{next_text}")

        return {
            "chunk_id": chunk_id,
            "metadata": meta,
            "content": center_content,
            "expanded_context": "\n\n---\n\n".join(expanded_context_parts),
            "prev_chunk_id": prev_id,
            "next_chunk_id": next_id,
        }
