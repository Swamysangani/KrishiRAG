from __future__ import annotations

import json
from unittest.mock import MagicMock, patch
from PIL import Image
import pytest
from pydantic import BaseModel

from app.config import settings
from app.llm.client import (
    ResilientLLMClient,
    create_vision_messages,
    process_image_to_base64_data_url,
)
from app.llm.fallback import LLMCache, RateLimitTracker
from scripts.check_models import verify_models


def test_settings_load_successfully():
    """Verify that settings correctly load YAML configurations."""
    assert settings.primary_provider == "groq"
    assert settings.fallback_provider == "openrouter"
    assert "routing_model" in settings.groq_models
    assert "generation_model" in settings.groq_models
    assert settings.openrouter_models.get("generation_model", "").endswith(":free")
    assert "pau.edu" in settings.trusted_domains
    assert "icar.org.in" in settings.trusted_domains


def test_rate_limit_tracker():
    """Verify rate limit cooldown logic and exponential backoff."""
    tracker = RateLimitTracker()
    assert not tracker.is_cooling_down("groq")

    # Record rate limit with 2 second delay
    tracker.record_rate_limit("groq", retry_after=2.0)
    assert tracker.is_cooling_down("groq")
    assert tracker.get_remaining_cooldown("groq") > 0.0

    # Record success clears cooldown
    tracker.record_success("groq")
    assert not tracker.is_cooling_down("groq")


def test_llm_cache(tmp_path):
    """Verify disk caching of LLM queries."""
    cache = LLMCache(cache_dir=tmp_path / "cache", ttl_seconds=60, enabled=True)
    messages = [{"role": "user", "content": "Kanak di bimari"}]
    
    # Cache miss
    assert cache.get("generation", messages, 0.1) is None

    # Cache set
    sample_response = {"content": "Peeli kungi treatment", "provider": "groq", "model": "openai/gpt-oss-120b"}
    cache.set("generation", messages, 0.1, sample_response)

    # Cache hit
    hit = cache.get("generation", messages, 0.1)
    assert hit is not None
    assert hit["content"] == "Peeli kungi treatment"


def test_openrouter_free_suffix_enforcement():
    """Verify that any OpenRouter model without :free is rejected or auto-fixed."""
    client = ResilientLLMClient()
    model = client.get_model_for_role("openrouter", "generation")
    assert model.endswith(":free")


@patch("app.llm.client.Groq")
def test_groq_primary_success(mock_groq_class):
    """Test primary Groq call succeeds without fallback."""
    mock_instance = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = "Apply recommended dosage of Propiconazole 25 EC."
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    mock_response.usage.prompt_tokens = 50
    mock_response.usage.completion_tokens = 20
    mock_response.usage.total_tokens = 70
    mock_instance.chat.completions.create.return_value = mock_response
    mock_groq_class.return_value = mock_instance

    client = ResilientLLMClient()
    client.groq_api_key = "mock_key"
    client._groq_client = mock_instance
    client.cache.enabled = False

    resp = client.chat_completion(
        messages=[{"role": "user", "content": "Wheat rust dosage"}],
        role="generation",
    )
    assert resp.provider == "groq"
    assert "Propiconazole" in resp.content
    assert resp.tokens_used.get("total_tokens") == 70


@patch("app.llm.client.httpx.Client")
@patch("app.llm.client.Groq")
def test_groq_429_falls_back_to_openrouter(mock_groq_class, mock_httpx_class):
    """Test that a Groq 429 RateLimitError triggers automatic OpenRouter fallback."""
    mock_groq = MagicMock()
    mock_groq.chat.completions.create.side_effect = Exception("HTTP 429: Rate limit exceeded")
    
    mock_http_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": "Fallback answer from OpenRouter free tier."}}],
        "usage": {"prompt_tokens": 40, "completion_tokens": 15, "total_tokens": 55},
    }
    mock_http_client.post.return_value = mock_resp
    mock_http_client.__enter__.return_value = mock_http_client
    mock_httpx_class.return_value = mock_http_client

    client = ResilientLLMClient()
    client.groq_api_key = "mock_groq_key"
    client.openrouter_api_key = "mock_or_key"
    client._groq_client = mock_groq
    client.cache.enabled = False

    resp = client.chat_completion(
        messages=[{"role": "user", "content": "Kisan Credit Card details"}],
        role="generation",
    )
    assert resp.provider == "openrouter"
    assert "Fallback answer" in resp.content
    assert client.rate_tracker.is_cooling_down("groq")


class GradingSchema(BaseModel):
    is_relevant: bool
    confidence: float
    reason: str


def test_chat_structured_parsing():
    """Test structured output JSON validation against Pydantic model."""
    client = ResilientLLMClient()
    fake_json = '{"is_relevant": true, "confidence": 0.95, "reason": "Mentions wheat stripe rust."}'
    
    with patch.object(client, "chat_completion") as mock_chat:
        mock_chat.return_value = MagicMock(content=fake_json)
        result = client.chat_structured(
            messages=[{"role": "user", "content": "Check doc"}],
            response_model=GradingSchema,
            role="grading",
        )
        assert result.is_relevant is True
        assert result.confidence == 0.95
        assert "stripe rust" in result.reason


def test_image_downscaling_and_compression():
    """Test that large images are downscaled to max 1024px and compressed as JPEG data URLs."""
    large_img = Image.new("RGB", (2000, 1500), color="green")
    data_url = process_image_to_base64_data_url(large_img, max_dimension=1024)
    assert data_url.startswith("data:image/jpeg;base64,")

    # Verify messages format
    msgs = create_vision_messages("Diagnose leaf", large_img, system_prompt="Agri Vision Expert")
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    assert isinstance(msgs[1]["content"], list)
    assert msgs[1]["content"][0]["type"] == "text"
    assert msgs[1]["content"][1]["type"] == "image_url"
    assert msgs[1]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


@patch("app.llm.client.Groq")
def test_groq_vision_primary_success(mock_groq_class):
    """Test Groq vision model (qwen/qwen3.8-27b) primary path."""
    mock_instance = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = "Detected Wheat Yellow Rust pustules on leaf surface."
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    mock_response.usage.prompt_tokens = 250
    mock_response.usage.completion_tokens = 40
    mock_response.usage.total_tokens = 290
    mock_instance.chat.completions.create.return_value = mock_response
    mock_groq_class.return_value = mock_instance

    client = ResilientLLMClient()
    client.groq_api_key = "mock_groq_key"
    client._groq_client = mock_instance
    client.cache.enabled = False

    test_img = Image.new("RGB", (100, 100), color="yellow")
    resp = client.chat_vision(prompt="What disease is this?", image_input=test_img)
    assert resp.provider == "groq"
    assert resp.model == "qwen/qwen3.8-27b"
    assert "Yellow Rust" in resp.content


@patch("app.llm.client.httpx.Client")
@patch("app.llm.client.Groq")
def test_groq_vision_429_falls_back_to_openrouter(mock_groq_class, mock_httpx_class):
    """Test Groq vision 429 rate limit triggers OpenRouter free vision fallback."""
    mock_groq = MagicMock()
    mock_groq.chat.completions.create.side_effect = Exception("HTTP 429: Groq vision rate limit")

    mock_http_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": "OpenRouter Vision Fallback: Diagnosed early blight."}}],
        "usage": {"prompt_tokens": 200, "completion_tokens": 30, "total_tokens": 230},
    }
    mock_http_client.post.return_value = mock_resp
    mock_http_client.__enter__.return_value = mock_http_client
    mock_httpx_class.return_value = mock_http_client

    client = ResilientLLMClient()
    client.groq_api_key = "mock_groq_key"
    client.openrouter_api_key = "mock_or_key"
    client._groq_client = mock_groq
    client.cache.enabled = False

    test_img = Image.new("RGB", (64, 64), color="brown")
    resp = client.chat_vision(prompt="Identify leaf spots", image_input=test_img)
    assert resp.provider == "openrouter"
    assert "OpenRouter Vision Fallback" in resp.content
    assert client.rate_tracker.is_cooling_down("groq")


@patch("app.llm.client.httpx.Client")
def test_null_groq_vision_routes_directly_to_openrouter(mock_httpx_class):
    """Test that vision requests automatically bypass Groq when groq.vision_model is null."""
    mock_http_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": "Leaf shows symptoms of Yellow Rust (Puccinia striiformis)."}}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
    }
    mock_http_client.post.return_value = mock_resp
    mock_http_client.__enter__.return_value = mock_http_client
    mock_httpx_class.return_value = mock_http_client

    client = ResilientLLMClient()
    client.groq_api_key = "mock_groq_key"
    client.openrouter_api_key = "mock_or_key"
    client.cache.enabled = False

    # Simulate groq vision configured as null
    with patch.dict(settings.models_config["llm"]["groq"], {"vision_model": None}):
        resp = client.chat_completion(
            messages=[{"role": "user", "content": "Analyze leaf photo"}],
            role="vision",
        )
        assert resp.provider == "openrouter"
        assert "Yellow Rust" in resp.content
