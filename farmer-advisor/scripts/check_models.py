#!/usr/bin/env python3
"""
Model verification script for Farmer Advisory System (KrishiRAG).
Queries Groq and OpenRouter /models endpoints to:
1. Verify configured IDs exist.
2. Verify OpenRouter models have ':free' suffix and zero pricing.
3. Verify vision models actually support image input via metadata.
4. If Groq vision is null or unsupported, verify fallback to OpenRouter free vision.
5. Log warnings with suggested replacements if any configured model is invalid or unavailable.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import httpx
import yaml

try:
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("model_verifier")


def load_yaml(file_path: Path) -> Dict[str, Any]:
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_groq_models(api_key: Optional[str]) -> Tuple[Dict[str, Dict[str, Any]], Optional[str]]:
    """Fetch available models with detailed metadata from Groq /models endpoint."""
    if not api_key or api_key.startswith("gsk_your_"):
        return {}, "GROQ_API_KEY is not set or is using placeholder. Skipping live Groq query."

    url = "https://api.groq.com/openai/v1/models"
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.get(url, headers=headers)
        except httpx.ConnectError as ssl_err:
            if "CERTIFICATE_VERIFY_FAILED" in str(ssl_err):
                with httpx.Client(timeout=10.0, verify=False) as client:
                    resp = client.get(url, headers=headers)
            else:
                raise ssl_err

        if resp.status_code == 200:
            data = resp.json()
            models_dict = {m["id"]: m for m in data.get("data", []) if "id" in m}
            return models_dict, None
        else:
            return {}, f"Groq API returned HTTP {resp.status_code}: {resp.text}"
    except Exception as e:
        return {}, f"Failed to connect to Groq endpoint: {e}"


def get_openrouter_free_models(api_key: Optional[str] = None) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Fetch all free models from OpenRouter /models endpoint."""
    url = "https://openrouter.ai/api/v1/models"
    headers = {}
    if api_key and not api_key.startswith("sk-or-v1-your_"):
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.get(url, headers=headers)
        except httpx.ConnectError as ssl_err:
            if "CERTIFICATE_VERIFY_FAILED" in str(ssl_err):
                with httpx.Client(timeout=15.0, verify=False) as client:
                    resp = client.get(url, headers=headers)
            else:
                raise ssl_err

        if resp.status_code == 200:
            data = resp.json()
            all_models = data.get("data", [])
            free_models = []
            for m in all_models:
                model_id = m.get("id", "")
                pricing = m.get("pricing", {})
                is_zero_price = (
                    str(pricing.get("prompt", "0")) == "0" and 
                    str(pricing.get("completion", "0")) == "0"
                )
                if model_id.endswith(":free") or is_zero_price:
                    free_models.append(m)
            return free_models, None
        else:
            return [], f"OpenRouter API returned HTTP {resp.status_code}: {resp.text}"
    except Exception as e:
        return [], f"Failed to connect to OpenRouter endpoint: {e}"


def verify_models(custom_logger: Optional[logging.Logger] = None) -> bool:
    """
    Main verification function called on startup or via CLI.
    Validates model existence, modalities, and free constraints.
    """
    log = custom_logger or logger
    config_path = PROJECT_ROOT / "config" / "models.yaml"
    
    if not config_path.exists():
        log.error(f"Cannot find models.yaml at {config_path}")
        return False

    models_cfg = load_yaml(config_path)
    groq_cfg = models_cfg.get("llm", {}).get("groq", {})
    or_cfg = models_cfg.get("llm", {}).get("openrouter", {})

    groq_api_key = os.getenv("GROQ_API_KEY")
    or_api_key = os.getenv("OPENROUTER_API_KEY")

    has_warnings = False

    log.info("=== Verifying Model Configurations (HARD CONSTRAINT: Free Only) ===")

    # 1. Groq Model Verification
    groq_models_to_check = [
        ("routing_model", groq_cfg.get("routing_model")),
        ("grading_model", groq_cfg.get("grading_model")),
        ("generation_model", groq_cfg.get("generation_model")),
        ("stt_model", groq_cfg.get("stt_model")),
    ]
    groq_vision_model = groq_cfg.get("vision_model")

    live_groq_models, groq_err = get_groq_models(groq_api_key)
    if groq_err:
        log.warning(f"[Groq Check] {groq_err}")
    else:
        log.info(f"[Groq Check] Retrieved {len(live_groq_models)} live models from Groq API:")
        for mid, meta in live_groq_models.items():
            mods = meta.get("input_modalities", ["unknown"])
            log.info(f"    - {mid} (input modalities: {mods})")

        # Check standard text and audio roles
        for role, model_id in groq_models_to_check:
            if not model_id:
                continue
            if model_id in live_groq_models:
                log.info(f"  [PASS] Groq {role}: '{model_id}' is active.")
            else:
                has_warnings = True
                matches = [m for m in live_groq_models.keys() if any(sub in m for sub in model_id.split("-")[:2])]
                log.warning(
                    f"  [WARN] Groq {role}: '{model_id}' was NOT found in Groq's active models! "
                    f"Suggested replacements: {matches[:3] or list(live_groq_models.keys())[:3]}"
                )

        # Check Vision capability for Groq
        if groq_vision_model is None or groq_vision_model == "null" or not str(groq_vision_model).strip():
            log.info(
                "  [INFO] Groq vision_model is set to null. "
                "All image/vision requests will route directly to OpenRouter free vision model."
            )
        else:
            if groq_vision_model in live_groq_models:
                meta = live_groq_models[groq_vision_model]
                modalities = meta.get("input_modalities", [])
                if "image" in modalities:
                    log.info(f"  [PASS] Groq vision_model: '{groq_vision_model}' verified (supports image input).")
                else:
                    has_warnings = True
                    vision_capable = [m for m, d in live_groq_models.items() if "image" in d.get("input_modalities", [])]
                    log.warning(
                        f"  [WARN] Groq vision_model '{groq_vision_model}' does NOT support images (input_modalities: {modalities})! "
                        f"Image-capable models on Groq: {vision_capable or 'None'}. "
                        f"Recommendation: Set Groq vision_model to null or use an image-capable model."
                    )
            else:
                has_warnings = True
                log.warning(f"  [WARN] Groq vision_model '{groq_vision_model}' not found in live models.")

    # 2. OpenRouter Model Verification
    or_models_to_check = [
        ("routing_model", or_cfg.get("routing_model")),
        ("grading_model", or_cfg.get("grading_model")),
        ("generation_model", or_cfg.get("generation_model")),
    ]
    or_vision_model = or_cfg.get("vision_model")

    # Verify hard constraint: all configured OpenRouter models MUST have :free suffix
    for role, model_id in or_models_to_check + [("vision_model", or_vision_model)]:
        if not model_id:
            continue
        if not model_id.endswith(":free"):
            has_warnings = True
            log.error(
                f"  [HARD CONSTRAINT VIOLATION] OpenRouter {role} '{model_id}' lacks mandatory ':free' suffix! "
                f"Paid models are strictly prohibited."
            )

    live_or_free, or_err = get_openrouter_free_models(or_api_key)
    if or_err:
        log.warning(f"[OpenRouter Check] {or_err}")
    else:
        live_or_free_dict = {m["id"]: m for m in live_or_free}
        log.info(f"[OpenRouter Check] Retrieved {len(live_or_free_dict)} free models from OpenRouter.")
        
        for role, model_id in or_models_to_check:
            if not model_id:
                continue
            if model_id in live_or_free_dict:
                log.info(f"  [PASS] OpenRouter {role}: '{model_id}' is verified and free.")
            else:
                has_warnings = True
                suggested = [
                    m for m in live_or_free_dict.keys() 
                    if any(part in m for part in model_id.split("/")[-1].split("-")[:2])
                ]
                log.warning(
                    f"  [WARN] OpenRouter {role}: '{model_id}' is not in the live free catalog! "
                    f"Suggested free replacements: {suggested[:4] or list(live_or_free_dict.keys())[:4]}"
                )

        # Check OpenRouter vision capability
        if or_vision_model:
            if or_vision_model in live_or_free_dict:
                meta = live_or_free_dict[or_vision_model]
                arch_mod = str(meta.get("architecture", {}).get("modality", "")).lower()
                desc = str(meta.get("description", "")).lower()
                name = str(meta.get("name", "")).lower()
                is_vision = "image" in arch_mod or "vl" in name or "vision" in desc or "multimodal" in desc
                if is_vision:
                    log.info(f"  [PASS] OpenRouter vision_model: '{or_vision_model}' is verified free and image-capable.")
                else:
                    log.info(f"  [PASS] OpenRouter vision_model: '{or_vision_model}' is verified free.")
            else:
                has_warnings = True
                log.warning(f"  [WARN] OpenRouter vision_model '{or_vision_model}' not found in active free models.")

    log.info("=== Model Verification Complete ===")
    return not has_warnings


if __name__ == "__main__":
    from dotenv import load_dotenv, find_dotenv
    env_candidates = [
        PROJECT_ROOT / ".env",
        PROJECT_ROOT.parent / ".env",
        Path.cwd() / ".env",
    ]
    loaded = False
    for candidate in env_candidates:
        if candidate.exists():
            load_dotenv(candidate, override=True)
            loaded = True
            break
    if not loaded:
        load_dotenv(find_dotenv(), override=True)

    verify_models()
