from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import yaml
from pydantic import BaseModel, Field

from app.config import settings
from app.graph.state import GraphState
from app.llm.client import get_llm_client

logger = logging.getLogger("krishi.nodes.query_analysis")

# Knowledge Base Coverage
KB_CROPS = {"wheat", "barley", "gram", "chickpea", "lentil", "mustard", "raya", "gobhi sarson", "toria"}
KNOWN_NON_KB_CROPS = {"rice", "paddy", "cotton", "sugarcane", "maize", "moong", "urad", "groundnut", "soybean", "potato", "onion"}
KB_SCHEMES = {"pmfby", "pmkmy", "aif", "wbcis"}
KNOWN_NON_KB_SCHEMES = {"pmkisan", "pm-kisan", "kcc"}

GREETINGS = {
    "ਸਤਿ ਸ੍ਰੀ ਅਕਾਲ", "ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ", "ਨਮਸਤੇ", "नमस्ते", "प्रणाम",
    "hello", "hi", "hey", "good morning", "good evening", "sat sri akal",
    "kem cho", "ram ram", "radhe radhe",
}


def load_glossary() -> Dict[str, Any]:
    glossary_path = Path(__file__).resolve().parent.parent.parent / "config" / "glossary.yaml"
    if glossary_path.exists():
        try:
            with open(glossary_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            logger.warning(f"Failed to load glossary.yaml: {e}")
    return {}


GLOSSARY = load_glossary()


def detect_language(text: str) -> str:
    """
    Detect language based on Unicode script ranges:
    - Gurmukhi: \u0A00-\u0A7F -> 'pa' (Punjabi)
    - Devanagari: \u0900-\u097F -> 'hi' (Hindi)
    - Else: 'en' (English)
    """
    has_gurmukhi = bool(re.search(r"[\u0A00-\u0A7F]", text))
    has_devanagari = bool(re.search(r"[\u0900-\u097F]", text))

    if has_gurmukhi:
        return "pa"
    elif has_devanagari:
        return "hi"
    return "en"


def glossary_translate_to_english(text: str, lang: str) -> Tuple[str, Optional[str], Optional[str], Optional[str]]:
    """
    Use config/glossary.yaml to translate regional farm terms and extract crop, problem_type.
    Returns: (english_query, detected_crop, detected_scheme, detected_problem)
    """
    text_lower = text.lower()
    detected_crop: Optional[str] = None
    detected_scheme: Optional[str] = None
    detected_problem: Optional[str] = None
    translated_tokens: List[str] = []

    # Scheme detection
    if "pm-kisan" in text_lower or "pmkisan" in text_lower or "samman nidhi" in text_lower or "ਸੰਮਾਨ ਨਿਧੀ" in text_lower or "सम्मान निधि" in text_lower:
        detected_scheme = "pmkisan"
    elif "pmfby" in text_lower or "fasal bima" in text_lower or "ਫਸਲ ਬੀਮਾ" in text_lower or "फसल बीमा" in text_lower:
        detected_scheme = "pmfby"
    elif "pm-kmy" in text_lower or "pmkmy" in text_lower or "maan dhan" in text_lower or "ਮਾਨ ਧਨ" in text_lower or "मान धन" in text_lower:
        detected_scheme = "pmkmy"
    elif "aif" in text_lower or "infrastructure fund" in text_lower:
        detected_scheme = "aif"
    elif "wbcis" in text_lower or "weather based" in text_lower:
        detected_scheme = "wbcis"
    elif "kcc" in text_lower or "kisan credit" in text_lower:
        detected_scheme = "kcc"

    sub_dict = GLOSSARY.get("punjabi" if lang == "pa" else ("hindi" if lang == "hi" else ""), {})
    
    # Process multi-word phrases first
    working_text = text
    for cat in ["diseases_and_pests", "practices_and_inputs", "crops"]:
        category_dict = sub_dict.get(cat, {})
        for term, eng in category_dict.items():
            if term in working_text:
                if cat == "crops" and not detected_crop:
                    # Clean crop string e.g. "paddy/rice" -> "rice", "wheat" -> "wheat"
                    c = eng.split("/")[0].strip()
                    if "rice" in eng:
                        c = "rice"
                    elif "cotton" in eng:
                        c = "cotton"
                    elif "mustard" in eng:
                        c = "mustard"
                    detected_crop = c
                elif cat == "diseases_and_pests" and not detected_problem:
                    detected_problem = "disease" if "rust" in eng or "smut" in eng or "rot" in eng or "bunt" in eng else "pest"
                elif cat == "practices_and_inputs" and not detected_problem:
                    if "sowing" in eng or "transplanting" in eng:
                        detected_problem = "sowing"
                    elif "fertilizer" in eng or "urea" in eng or "dap" in eng:
                        detected_problem = "fertilizer"
                    elif "weed" in eng or "phalaris" in eng:
                        detected_problem = "weeds"
                working_text = working_text.replace(term, f" {eng} ")

    # English query tokens cleanup
    # Strip common Indic grammar filler words and punctuation
    cleaned_english = re.sub(r"[\u0900-\u097F\u0A00-\u0A7F\?\.\,\!]", " ", working_text)
    cleaned_english = " ".join(cleaned_english.split())

    # Fallback crop detection in English words
    eng_lower = cleaned_english.lower()
    if not detected_crop:
        if "wheat" in eng_lower or "gehun" in eng_lower or "kanak" in eng_lower:
            detected_crop = "wheat"
        elif "rice" in eng_lower or "paddy" in eng_lower or "dhan" in eng_lower or "jhona" in eng_lower:
            detected_crop = "rice"
        elif "mustard" in eng_lower or "sarson" in eng_lower or "raya" in eng_lower:
            detected_crop = "mustard"
        elif "cotton" in eng_lower or "narma" in eng_lower or "kapas" in eng_lower:
            detected_crop = "cotton"
        elif "sugarcane" in eng_lower or "ganna" in eng_lower or "kamaad" in eng_lower:
            detected_crop = "sugarcane"
        elif "barley" in eng_lower or "jau" in eng_lower:
            detected_crop = "barley"
        elif "gram" in eng_lower or "chickpea" in eng_lower or "chana" in eng_lower or "chhole" in eng_lower:
            detected_crop = "gram"

    return cleaned_english, detected_crop, detected_scheme, detected_problem


class LLMQueryAnalysisSchema(BaseModel):
    detected_language: str = Field(description="Language code: pa, hi, or en")
    english_query: str = Field(description="Normalized English search query for retrieval")
    crop: Optional[str] = Field(None, description="Crop name in English (e.g. wheat, rice, mustard) or null")
    season: Optional[str] = Field(None, description="Season (e.g. rabi, kharif) or null")
    scheme: Optional[str] = Field(None, description="Scheme identifier (e.g. pmfby, pmkmy, pmkisan) or null")
    problem_type: str = Field(description="disease, pest, fertilizer, sowing, scheme, weather, price, greeting, off_topic, or other")


def query_analysis_node(state: GraphState) -> Dict[str, Any]:
    """
    Node 1: Query Analysis
    - Detects language (pa, hi, en)
    - Translates regional farm terms to English using config/glossary.yaml
    - Extracts crop, season, scheme, problem type
    - Checks whether crop/scheme is available in authentic KB
    """
    user_query = state.get("user_query", "").strip()
    logs = list(state.get("trace_logs", []))
    logs.append(f"[query_analysis] Processing query: '{user_query}'")

    lang = detect_language(user_query)
    logs.append(f"[query_analysis] Detected language: {lang}")

    # Check for greeting or chitchat
    uq_clean = user_query.strip().lower()
    is_greeting = any(g in uq_clean for g in GREETINGS) or uq_clean in ["hello", "hi", "hey", "ਸਤਿ ਸ੍ਰੀ ਅਕਾਲ", "नमस्ते"]
    
    # Check for off-topic
    off_topic_keywords = ["passport", "visa", "cricket", "movie", "cinema", "bollywood", "python programming", "stock market bitcoin"]
    is_off_topic = any(ot in uq_clean for ot in off_topic_keywords)

    if is_greeting:
        logs.append("[query_analysis] Identified as greeting / chitchat")
        return {
            "language": lang,
            "english_query": "greeting",
            "crop": None,
            "season": None,
            "scheme": None,
            "problem_type": "greeting",
            "route": "chitchat",
            "missing_kb_crop_or_scheme": False,
            "trace_logs": logs,
        }

    if is_off_topic:
        logs.append("[query_analysis] Identified as off-topic")
        return {
            "language": lang,
            "english_query": user_query,
            "crop": None,
            "season": None,
            "scheme": None,
            "problem_type": "off_topic",
            "route": "chitchat",  # route off_topic to direct response
            "missing_kb_crop_or_scheme": False,
            "trace_logs": logs,
        }

    # Deterministic glossary mapping
    glossary_eng, det_crop, det_scheme, det_problem = glossary_translate_to_english(user_query, lang)

    # Low reasoning effort structured query analysis via routing_model
    final_eng = glossary_eng
    final_crop = det_crop
    final_scheme = det_scheme
    final_problem = det_problem or ("scheme" if det_scheme else "other")
    final_season = "rabi" if final_crop in ["wheat", "mustard", "barley", "gram", "lentil"] else None

    # Check KB coverage
    missing_kb = False
    if final_crop and (final_crop in KNOWN_NON_KB_CROPS or final_crop not in KB_CROPS):
        missing_kb = True
        logs.append(f"[query_analysis] Crop '{final_crop}' is NOT in currently indexed knowledge base")
    elif final_scheme and (final_scheme in KNOWN_NON_KB_SCHEMES or final_scheme not in KB_SCHEMES):
        missing_kb = True
        logs.append(f"[query_analysis] Scheme '{final_scheme}' is NOT in currently indexed knowledge base")

    # If glossary translation yielded good English query
    if not final_eng or len(final_eng.split()) < 2:
        # Fallback to combining detected terms
        parts = [p for p in [final_crop, final_problem, final_scheme] if p]
        final_eng = " ".join(parts) if parts else user_query

    logs.append(f"[query_analysis] Standardized English query: '{final_eng}' | Crop: {final_crop} | Scheme: {final_scheme} | Problem: {final_problem} | Missing KB: {missing_kb}")

    return {
        "language": lang,
        "english_query": final_eng,
        "crop": final_crop,
        "season": final_season,
        "scheme": final_scheme,
        "problem_type": final_problem,
        "missing_kb_crop_or_scheme": missing_kb,
        "trace_logs": logs,
    }
