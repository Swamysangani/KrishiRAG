from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch
from pydantic import BaseModel

from app.graph.builder import build_farmer_advisor_graph
from app.graph.state import GraphState
from app.guards.dose_guard import (
    verify_doses_in_context,
    verify_product_dose_pairings,
)
from app.nodes.query_analysis import query_analysis_node, detect_language
from app.nodes.router import router_node
from app.nodes.retrieval import retrieval_node
from app.nodes.graders import retrieval_grader_node, RetrievalGradingSchema
from app.nodes.rewrite import query_rewrite_node
from app.nodes.web_search import web_search_node
from app.nodes.generator import generator_node


# --- 1. Query Analysis Tests ---

def test_language_detection():
    assert detect_language("ਕਣਕ ਵਿੱਚ ਪੀਲੀ ਕੁੰਗੀ ਦਾ ਇਲਾਜ ਦੱਸੋ") == "pa"
    assert detect_language("पंजाब में गेहूं की बुवाई का समय क्या है?") == "hi"
    assert detect_language("What is the sowing time of wheat?") == "en"


def test_query_analysis_punjabi_yellow_rust():
    state: GraphState = {"user_query": "ਕਣਕ ਵਿੱਚ ਪੀਲੀ ਕੁੰਗੀ ਦਾ ਇਲਾਜ ਦੱਸੋ", "trace_logs": []}
    res = query_analysis_node(state)
    assert res["language"] == "pa"
    assert res["crop"] == "wheat"
    assert res["problem_type"] == "disease"
    assert res["missing_kb_crop_or_scheme"] is False
    assert "yellow rust" in res["english_query"].lower()


def test_query_analysis_hindi_sowing():
    state: GraphState = {"user_query": "पंजाब में गेहूं की बुवाई का समय क्या है?", "trace_logs": []}
    res = query_analysis_node(state)
    assert res["language"] == "hi"
    assert res["crop"] == "wheat"
    assert res["problem_type"] == "sowing"
    assert res["missing_kb_crop_or_scheme"] is False
    assert "sowing" in res["english_query"].lower()


def test_query_analysis_rice_out_of_kb():
    state: GraphState = {"user_query": "धान की रोपाई कब करें?", "trace_logs": []}
    res = query_analysis_node(state)
    assert res["language"] == "hi"
    assert res["crop"] == "rice"
    assert res["missing_kb_crop_or_scheme"] is True


def test_query_analysis_pmkisan_out_of_kb():
    state: GraphState = {"user_query": "PM-KISAN scheme eligibility", "trace_logs": []}
    res = query_analysis_node(state)
    assert res["scheme"] == "pmkisan"
    assert res["missing_kb_crop_or_scheme"] is True


def test_query_analysis_greeting():
    state: GraphState = {"user_query": "ਸਤਿ ਸ੍ਰੀ ਅਕਾਲ ਜੀ", "trace_logs": []}
    res = query_analysis_node(state)
    assert res["language"] == "pa"
    assert res["route"] == "chitchat"
    assert res["problem_type"] == "greeting"


def test_query_analysis_off_topic():
    state: GraphState = {"user_query": "How to apply for passport online?", "trace_logs": []}
    res = query_analysis_node(state)
    assert res["route"] == "chitchat"
    assert res["problem_type"] == "off_topic"


# --- 2. Router Tests ---

def test_router_clarify_when_crop_missing():
    state: GraphState = {
        "user_query": "ਸੁੰਡੀ ਦੀ ਦਵਾਈ ਦੱਸੋ",
        "language": "pa",
        "crop": None,
        "scheme": None,
        "problem_type": "pest",
        "trace_logs": [],
    }
    res = router_node(state)
    assert res["route"] == "clarify"
    assert "ਤੁਸੀਂ ਕਿਸ ਫ਼ਸਲ ਬਾਰੇ ਪੁੱਛ ਰਹੇ ਹੋ?" in res["clarification_question"]


def test_router_rag_for_in_kb_crop():
    state: GraphState = {
        "user_query": "wheat yellow rust spray",
        "crop": "wheat",
        "problem_type": "disease",
        "trace_logs": [],
    }
    res = router_node(state)
    assert res["route"] == "rag"


# --- 3. Retrieval & Grader Tests ---

def test_retrieval_skips_when_missing_kb():
    state: GraphState = {
        "english_query": "rice transplanting",
        "crop": "rice",
        "missing_kb_crop_or_scheme": True,
        "trace_logs": [],
    }
    res = retrieval_node(state)
    assert res["chunks"] == []
    assert res["retrieval_grade"] == "not_relevant"


def test_retrieval_grader_relevant_on_high_score():
    state: GraphState = {
        "english_query": "yellow rust control",
        "chunks": [{"main_content": "Spray Caviet 25 WG @ 200 g", "rerank_score": 0.85}],
        "trace_logs": [],
    }
    res = retrieval_grader_node(state)
    assert res["retrieval_grade"] == "relevant"


def test_query_rewrite_increments_retry():
    with patch("app.nodes.rewrite.get_llm_client") as mock_get_client:
        mock_client = MagicMock()
        class DummyRewrite(BaseModel):
            improved_query: str = "wheat stripe rust fungicide control"
            rationale: str = "added synonyms"
        mock_client.chat_structured.return_value = DummyRewrite()
        mock_get_client.return_value = mock_client

        state: GraphState = {
            "english_query": "yellow rust spray",
            "retry_count": 0,
            "crop": "wheat",
            "problem_type": "disease",
            "trace_logs": [],
        }
        res = query_rewrite_node(state)
        assert res["retry_count"] == 1
        assert res["english_query"] == "wheat stripe rust fungicide control"


# --- 4. Web Search Guard Test ---

def test_web_search_pesticide_prohibition():
    state: GraphState = {
        "english_query": "yellow rust fungicide spray dose per acre",
        "problem_type": "disease",
        "trace_logs": [],
    }
    res = web_search_node(state)
    assert "[Safety Guard]" in res["web_search_results"]
    assert "strictly prohibited for chemical pesticide or fungicide dosage" in res["web_search_results"]


# --- 5. Deterministic Dose Guard in Code ---

def test_dose_guard_in_code_exact_match():
    context = ["Caviet 25 WG @ 200 g or Nativo 75 WG @ 120 g in 200 litres of water per acre"]
    valid_answer = "Spray Caviet 25 WG @ 200 g in 200 litres of water per acre."
    is_valid, unverified = verify_doses_in_context(valid_answer, context)
    assert is_valid is True
    assert unverified == []


def test_dose_guard_in_code_detects_unverified_dose():
    context = ["Caviet 25 WG @ 200 g in 200 litres of water per acre"]
    hallucinated_answer = "Spray Caviet 25 WG @ 500 g in 400 litres of water per acre."
    is_valid, unverified = verify_doses_in_context(hallucinated_answer, context)
    assert is_valid is False
    assert "500 g" in unverified
    assert "400 litre" in unverified


def test_dose_guard_in_code_rejects_unit_conversion():
    context = ["Spray the crop with 300 g Taqat 75 WP or Caviet 25 WG in 200 litres of water per acre."]
    # Attempted mental conversion: 300 g -> 0.3 kg
    converted_answer = "Apply Caviet 25 WG @ 0.3 kg in 200 litres of water per acre."
    is_valid, unverified = verify_doses_in_context(converted_answer, context)
    assert is_valid is False
    assert "0.3 kg" in unverified


def test_product_dose_pairing_caviet_valid_shared_dose():
    # Authentic text from pp_rabi.pdf page 27: 300 g Taqat 75 WP or Caviet 25 WG
    context = [
        "Spray the crop with 300 g Taqat 75 WP or Caviet 25 WG or 120 g Nativo 75 WG "
        "or 200 mL Ampact Extra 25.5 SC in 200 litres of water per acre."
    ]
    # Valid pairing: Caviet with shared 300 g
    answer_valid = "Spray the crop with Caviet 25 WG at 300 g in 200 litres of water per acre."
    is_valid, mismatches = verify_product_dose_pairings(answer_valid, context)
    assert is_valid is True
    assert mismatches == []


def test_product_dose_pairing_caviet_mismatched_dose():
    # Hallucination: assigning 200 g or 120 g to Caviet (swapping with Ampact Extra or Nativo)
    context = [
        "Spray the crop with 300 g Taqat 75 WP or Caviet 25 WG or 120 g Nativo 75 WG "
        "or 200 mL Ampact Extra 25.5 SC in 200 litres of water per acre."
    ]
    answer_mismatched = "Spray the crop with Caviet 25 WG at 200 g in 200 litres of water per acre."
    is_valid, mismatches = verify_product_dose_pairings(answer_mismatched, context)
    assert is_valid is False
    assert any("Caviet incorrectly paired with 200 g" in m for m in mismatches)


def test_dose_guard_catches_ungrounded_duration_interval():
    # Source mentions monitoring in December, no 5-7 days interval
    context = ["Monitor the crop from 2nd week of December onward. Spray when yellow rust appears."]
    answer_hallucinated_interval = "Spray the crop and repeat every 5-7 days for 2-3 weeks."
    is_valid, unverified = verify_doses_in_context(answer_hallucinated_interval, context)
    assert is_valid is False
    assert "5-7 days" in unverified or "2-3 weeks" in unverified



# --- 6. End-to-End Graph Execution with Mocked LLM ---

def test_end_to_end_graph_greeting():
    graph = build_farmer_advisor_graph()
    initial_state: GraphState = {
        "user_query": "ਸਤਿ ਸ੍ਰੀ ਅਕਾਲ ਜੀ",
        "trace_logs": [],
    }
    result = graph.invoke(initial_state)
    assert result["language"] == "pa"
    assert result["route"] == "chitchat"
    assert "ਕ੍ਰਿਸ਼ੀ ਸਹਾਇਕ" in result["generation"]
    assert result["dose_guard_passed"] is True


def test_end_to_end_graph_off_topic():
    graph = build_farmer_advisor_graph()
    initial_state: GraphState = {
        "user_query": "How to apply for passport online?",
        "trace_logs": [],
    }
    result = graph.invoke(initial_state)
    assert result["route"] == "chitchat"
    assert "specifically dedicated to providing authentic advice for agriculture" in result["generation"]


def test_end_to_end_graph_rice_out_of_kb():
    graph = build_farmer_advisor_graph()
    initial_state: GraphState = {
        "user_query": "धान की रोपाई कब करें?",
        "trace_logs": [],
    }
    result = graph.invoke(initial_state)
    assert result["language"] == "hi"
    assert result["missing_kb_crop_or_scheme"] is True
    assert "ज्ञान भंडार" in result["generation"]
    assert "रबी" in result["generation"]
    assert len(result.get("chunks", [])) == 0


def test_end_to_end_graph_pmkisan_out_of_kb():
    graph = build_farmer_advisor_graph()
    initial_state: GraphState = {
        "user_query": "PM-KISAN scheme eligibility",
        "trace_logs": [],
    }
    result = graph.invoke(initial_state)
    assert result["missing_kb_crop_or_scheme"] is True
    assert "PM-KISAN" in result["generation"]
    assert "https://pmkisan.gov.in" in result["generation"]
    assert len(result.get("chunks", [])) == 0
