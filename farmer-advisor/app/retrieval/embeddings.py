from __future__ import annotations

import logging
from typing import List, Optional
from sentence_transformers import SentenceTransformer

from app.config import settings

logger = logging.getLogger("krishi.retrieval.embeddings")


class LocalMultilingualEmbedder:
    """
    Local embedding wrapper using HuggingFace sentence-transformers.
    Model: intfloat/multilingual-e5-small (or BAAI/bge-m3)
    Enforces required prefixes:
      - 'passage: ' for document passages during ingestion
      - 'query: ' for user search queries during retrieval
    Runs 100% locally on CPU or CUDA without any external paid API.
    """

    def __init__(self, model_name: Optional[str] = None):
        cfg = settings.embeddings_config
        self.model_name = model_name or cfg.get("model_name", "intfloat/multilingual-e5-small")
        self.normalize = cfg.get("normalize_embeddings", True)
        
        logger.info(f"Loading local embedding model: {self.model_name}")
        try:
            self._model = SentenceTransformer(self.model_name, local_files_only=True)
        except Exception:
            self._model = SentenceTransformer(self.model_name)
        if hasattr(self._model, "get_embedding_dimension"):
            self.dimension = self._model.get_embedding_dimension()
        else:
            self.dimension = self._model.get_sentence_embedding_dimension()
        logger.info(f"Loaded embedding model '{self.model_name}' (dimension: {self.dimension})")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embed document chunks for vector DB storage.
        Prepends 'passage: ' prefix required by multilingual-e5 models.
        """
        prefixed_texts = []
        for t in texts:
            clean = t.strip()
            if not clean.startswith("passage:"):
                prefixed_texts.append(f"passage: {clean}")
            else:
                prefixed_texts.append(clean)

        embeddings = self._model.encode(
            prefixed_texts,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """
        Embed a single user query for search.
        Prepends 'query: ' prefix required by multilingual-e5 models.
        """
        clean = query.strip()
        if not clean.startswith("query:"):
            prefixed = f"query: {clean}"
        else:
            prefixed = clean

        embedding = self._model.encode(
            [prefixed],
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embedding[0].tolist()


# Global embedding instance cached in memory
_embedder_instance: Optional[LocalMultilingualEmbedder] = None


def get_embedder() -> LocalMultilingualEmbedder:
    global _embedder_instance
    if _embedder_instance is None:
        _embedder_instance = LocalMultilingualEmbedder()
    return _embedder_instance
