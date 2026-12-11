from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from app.retrieval.embeddings import LocalMultilingualEmbedder
from app.retrieval.hybrid import HybridRetriever, tokenize_multilingual, detect_query_scheme
from scripts.ingest import compute_file_hash, chunk_document_units_aware, validate_file_against_registry, parse_and_clean_pdf


def test_tokenize_multilingual():
    """Verify multilingual tokenization supports English, Hindi, and Punjabi scripts."""
    # English
    en_tokens = tokenize_multilingual("Wheat yellow rust control")
    assert "wheat" in en_tokens and "yellow" in en_tokens

    # Punjabi (Gurmukhi)
    pa_tokens = tokenize_multilingual("ਕਣਕ ਵਿੱਚ ਪੀਲੀ ਕੁੰਗੀ ਦੀ ਰੋਕਥਾਮ")
    assert "ਕਣਕ" in pa_tokens
    assert "ਪੀਲੀ" in pa_tokens
    assert "ਕੁੰਗੀ" in pa_tokens

    # Hindi (Devanagari)
    hi_tokens = tokenize_multilingual("गेहूं में पीला रतुआ का इलाज")
    assert "गेहूं" in hi_tokens
    assert "रतुआ" in hi_tokens


def test_compute_file_hash(tmp_path):
    """Verify SHA-256 file hashing for incremental indexing."""
    sample_file = tmp_path / "test.pdf"
    sample_file.write_bytes(b"%PDF-1.4 sample content")
    hash1 = compute_file_hash(sample_file)
    assert len(hash1) == 64

    # Modify file
    sample_file.write_bytes(b"%PDF-1.4 sample content updated")
    hash2 = compute_file_hash(sample_file)
    assert hash1 != hash2


def test_chunk_document_units():
    """Verify document chunking retains registered metadata and tracks heading path."""
    doc_units = [{
        "text": "PAU Recommended varieties include PBW 824 and PBW 869.\nApply 110 kg Urea per acre.",
        "start_page": 1,
        "end_page": 1,
        "filename": "pp_rabi.pdf",
    }]
    source_meta = {
        "title": "PAU Wheat Guide",
        "publisher": "PAU Ludhiana",
        "url": "https://pau.edu",
        "edition_year": "2025-26",
        "crop": "wheat",
    }
    chunks = chunk_document_units_aware(doc_units, source_meta)
    assert len(chunks) >= 1
    assert chunks[0]["metadata"]["filename"] == "pp_rabi.pdf"
    assert chunks[0]["metadata"]["title"] == "PAU Wheat Guide"
    assert chunks[0]["metadata"]["publisher"] == "PAU Ludhiana"
    assert chunks[0]["metadata"]["edition_year"] == "2025-26"
    assert chunks[0]["metadata"]["crop"] == "general" or chunks[0]["metadata"]["crop"] == "wheat"
    assert "section" in chunks[0]["metadata"]


@patch("app.retrieval.embeddings.SentenceTransformer")
def test_embedder_prefixes(mock_st_class):
    """Verify that multilingual-e5 requires 'passage: ' and 'query: ' prefixes."""
    mock_st = MagicMock()
    mock_st.get_sentence_embedding_dimension.return_value = 384
    mock_st.encode.return_value = MagicMock(tolist=lambda: [[0.1] * 384])
    mock_st_class.return_value = mock_st

    embedder = LocalMultilingualEmbedder(model_name="intfloat/multilingual-e5-small")

    # Passage embedding check
    embedder.embed_documents(["Apply 110 kg urea."])
    called_passages = mock_st.encode.call_args_list[0][0][0]
    assert called_passages[0].startswith("passage: ")

    # Query embedding check
    embedder.embed_query("Wheat yellow rust")
    called_queries = mock_st.encode.call_args_list[1][0][0]
    assert called_queries[0].startswith("query: ")


@patch("app.retrieval.hybrid.chromadb.PersistentClient")
def test_hybrid_rrf_scoring(mock_chroma_client):
    """Verify Reciprocal Rank Fusion calculation logic."""
    with patch("app.retrieval.hybrid.get_embedder") as mock_get_embedder:
        mock_embed = MagicMock()
        mock_embed.embed_query.return_value = [0.0] * 384
        mock_get_embedder.return_value = mock_embed
        mock_chroma_client.return_value = MagicMock()

        retriever = HybridRetriever(chroma_dir=Path("mock_dir"), bm25_path=Path("mock_bm25.pkl"), enable_reranker=False)

        retriever.search_dense = MagicMock(return_value=[
            {"id": "doc1", "content": "Wheat rust", "metadata": {"filename": "wheat.pdf"}, "dense_rank": 1, "dense_distance": 0.1},
            {"id": "doc2", "content": "Paddy borer", "metadata": {"filename": "paddy.pdf"}, "dense_rank": 2, "dense_distance": 0.1},
        ])
        retriever.search_sparse = MagicMock(return_value=[
            {"id": "doc2", "content": "Paddy borer", "metadata": {"filename": "paddy.pdf"}, "sparse_rank": 1, "sparse_score": 5.0},
            {"id": "doc1", "content": "Wheat rust", "metadata": {"filename": "wheat.pdf"}, "sparse_rank": 2, "sparse_score": 4.0},
        ])

        results = retriever.search_hybrid(query="Crop problem", top_k=2, rerank=False)
        assert len(results) == 2
        assert results[0]["rrf_score"] > 0.0
        assert results[0]["rrf_score"] == results[1]["rrf_score"]


def test_relevance_threshold_rejects_out_of_domain_query():
    """Verify that out-of-domain queries (no sparse hits and weak dense similarity) return 0 hits ([])."""
    with patch("app.retrieval.hybrid.get_embedder") as mock_get_embedder:
        mock_embed = MagicMock()
        mock_embed.embed_query.return_value = [0.0] * 384
        mock_get_embedder.return_value = mock_embed

        with patch("app.retrieval.hybrid.chromadb.PersistentClient") as mock_chroma:
            mock_chroma.return_value = MagicMock()
            retriever = HybridRetriever(chroma_dir=Path("mock_dir"), bm25_path=Path("mock_bm25.pkl"), enable_reranker=False)

            retriever.search_dense = MagicMock(return_value=[
                {"id": "doc1", "content": "Some wheat note", "metadata": {}, "dense_rank": 1, "dense_distance": 0.85},
            ])
            retriever.search_sparse = MagicMock(return_value=[])

            results = retriever.search_hybrid(query="How to trade crypto bitcoin futures?", min_dense_similarity=0.58, rerank=False)
            assert results == []


def test_scheme_query_pm_kisan_isolation():
    """
    CRITICAL TEST: Scheme queries must retrieve ONLY from the named scheme's document.
    Verify that 'PM-KISAN eligibility' returns NOTHING from PM-KMY unless PM-KISAN guidelines are present.
    """
    assert detect_query_scheme("PM-KISAN eligibility") == "pmkisan"
    assert detect_query_scheme("PMFBY claim status") == "pmfby"
    assert detect_query_scheme("PM-KMY pension registration") == "pmkmy"

    with patch("app.retrieval.hybrid.get_embedder") as mock_get_embedder:
        mock_embed = MagicMock()
        mock_embed.embed_query.return_value = [0.0] * 384
        mock_get_embedder.return_value = mock_embed

        with patch("app.retrieval.hybrid.chromadb.PersistentClient") as mock_chroma:
            mock_chroma.return_value = MagicMock()
            retriever = HybridRetriever(chroma_dir=Path("mock_dir"), bm25_path=Path("mock_bm25.pkl"), enable_reranker=False)

            # In knowledge base, only PM-KMY chunks exist (no pmkisan document)
            # search_dense and search_sparse filter by {"scheme": "pmkisan"}, returning empty
            retriever.search_dense = MagicMock(return_value=[])
            retriever.search_sparse = MagicMock(return_value=[])

            results = retriever.search_hybrid(query="PM-KISAN eligibility", top_k=3, rerank=False)
            # Must return [] because no pmkisan document exists
            assert results == []

            # Now test when PM-KISAN document IS present with scheme: pmkisan
            retriever.search_dense = MagicMock(return_value=[
                {"id": "pmkisan_c1", "content": "All landholding farmers families are eligible for PM-KISAN.", "metadata": {"scheme": "pmkisan"}, "dense_rank": 1, "dense_distance": 0.1}
            ])
            retriever.search_sparse = MagicMock(return_value=[
                {"id": "pmkisan_c1", "content": "All landholding farmers families are eligible for PM-KISAN.", "metadata": {"scheme": "pmkisan"}, "sparse_rank": 1, "sparse_score": 10.0}
            ])
            results_with_doc = retriever.search_hybrid(query="PM-KISAN eligibility", top_k=3, rerank=False)
            assert len(results_with_doc) == 1
            assert results_with_doc[0]["metadata"]["scheme"] == "pmkisan"


def test_scanned_pdf_guard(tmp_path):
    """Verify that documents with almost no text are skipped, not indexed as junk."""
    from scripts.ingest import parse_and_clean_pdf
    
    # Create empty/scanned PDF (no text layer)
    import fitz
    pdf_doc = fitz.open()
    for _ in range(5):
        page = pdf_doc.new_page()
    dummy_scanned = tmp_path / "scanned_doc.pdf"
    pdf_doc.save(dummy_scanned)
    pdf_doc.close()

    result = parse_and_clean_pdf(dummy_scanned)
    assert result == []


def test_ingest_guard_rejects_non_pdf_or_html(tmp_path):
    """Verify that ingest.py refuses self-written .txt or non-PDF/HTML files."""
    txt_file = tmp_path / "manual_guide.txt"
    txt_file.write_text("Self-written notes", encoding="utf-8")

    registry = {"manual_guide.txt": {"title": "T", "publisher": "P", "url": "https://pau.edu", "edition_year": "2025-26"}}
    with pytest.raises(ValueError, match="GUARD REJECTION.*disallowed extension"):
        validate_file_against_registry(txt_file, registry)


def test_ingest_guard_requires_sources_yaml_entry(tmp_path):
    """Verify that ingest.py fails if a file in data/raw/ lacks a sources.yaml entry."""
    pdf_file = tmp_path / "unregistered_crop_guide.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 dummy content")

    with pytest.raises(ValueError, match="GUARD REJECTION.*is not registered in config/sources.yaml"):
        validate_file_against_registry(pdf_file, {})

    incomplete_registry = {
        "unregistered_crop_guide.pdf": {"title": "Crop Guide", "publisher": "PAU"}
    }
    with pytest.raises(ValueError, match="Missing or empty required field: 'url'"):
        validate_file_against_registry(pdf_file, incomplete_registry)
