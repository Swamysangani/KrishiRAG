import pytest
from app.retrieval.hybrid import HybridRetriever

def test_regression_yellow_rust_retrieves_page_27():
    """Verify 'yellow rust wheat control' retrieves Page 27 (Printed Page 19) as top hit."""
    retriever = HybridRetriever(enable_reranker=True)
    results = retriever.search_hybrid("yellow rust wheat control", top_k=3, crop="wheat")
    assert len(results) > 0
    top_hit = results[0]
    meta = top_hit["metadata"]
    # Check page is 27 (or 27-28)
    assert meta["page_number"] in [27, 28] or "27" in str(meta.get("page_display", ""))
    assert "yellow" in top_hit["content"].lower() and "rust" in top_hit["content"].lower()


def test_regression_wheat_sowing_retrieves_page_13():
    """Verify 'wheat sowing time Punjab' retrieves Page 13 (Printed Page 5) as top hit."""
    retriever = HybridRetriever(enable_reranker=True)
    results = retriever.search_hybrid("wheat sowing time Punjab", top_k=3, crop="wheat")
    assert len(results) > 0
    top_hit = results[0]
    meta = top_hit["metadata"]
    assert meta["page_number"] in [13, 14] or "13" in str(meta.get("page_display", ""))
    assert "sowing" in top_hit["content"].lower() and "november" in top_hit["content"].lower()


def test_regression_pm_kisan_returns_empty():
    """Verify 'PM-KISAN eligibility' returns empty list since PM-KISAN guidelines are not in KB."""
    retriever = HybridRetriever(enable_reranker=True)
    results = retriever.search_hybrid("PM-KISAN eligibility", top_k=3)
    assert results == []


def test_regression_rice_returns_empty():
    """Verify 'rice blast disease control' returns empty list since rice is Kharif (not in Rabi KB)."""
    retriever = HybridRetriever(enable_reranker=True)
    results = retriever.search_hybrid("rice blast disease control", top_k=3, crop="rice")
    assert results == []
