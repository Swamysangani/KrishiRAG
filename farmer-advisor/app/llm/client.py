from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Type, TypeVar, Union
import base64
import io
from pathlib import Path
from PIL import Image
import httpx
from pydantic import BaseModel
from groq import Groq

try:
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass

from app.config import settings
from app.llm.fallback import LLMCache, RateLimitTracker

logger = logging.getLogger("krishi.llm.client")
T = TypeVar("T", bound=BaseModel)


def process_image_to_base64_data_url(
    image_input: Union[str, bytes, Path, Image.Image],
    max_dimension: int = 1024,
    jpeg_quality: int = 85,
) -> str:
    """
    Downscale and compress an image (max 1024px, JPEG) and return a standard base64 data URL.
    Supports file path, bytes, existing base64 string, or PIL Image.
    """
    img: Optional[Image.Image] = None

    if isinstance(image_input, Image.Image):
        img = image_input
    elif isinstance(image_input, (str, Path)) and (isinstance(image_input, Path) or not str(image_input).startswith("data:")):
        path = Path(image_input)
        if path.exists():
            img = Image.open(path)
        elif isinstance(image_input, str) and len(image_input) > 200:
            # Possible raw base64 string without data: header
            raw_bytes = base64.b64decode(image_input)
            img = Image.open(io.BytesIO(raw_bytes))
        else:
            raise FileNotFoundError(f"Image file not found: {image_input}")
    elif isinstance(image_input, str) and str(image_input).startswith("data:"):
        # Header present, decode to inspect and re-compress if needed
        header, b64_data = image_input.split(",", 1)
        raw_bytes = base64.b64decode(b64_data)
        img = Image.open(io.BytesIO(raw_bytes))
    elif isinstance(image_input, bytes):
        img = Image.open(io.BytesIO(image_input))
    else:
        raise ValueError(f"Unsupported image input type: {type(image_input)}")

    # Convert to RGB (handles RGBA, P, etc.)
    if img.mode != "RGB":
        img = img.convert("RGB")

    # Downscale if larger than max_dimension
    w, h = img.size
    if max(w, h) > max_dimension:
        if w >= h:
            new_w = max_dimension
            new_h = int(h * (max_dimension / w))
        else:
            new_h = max_dimension
            new_w = int(w * (max_dimension / h))
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # Compress to JPEG buffer
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    b64_str = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64_str}"


def create_vision_messages(
    prompt: str,
    image_input: Union[str, bytes, Path, Image.Image],
    system_prompt: Optional[str] = None,
    max_dimension: int = 1024,
) -> List[Dict[str, Any]]:
    """Format messages for multimodal OpenAI/Groq/OpenRouter vision endpoints."""
    data_url = process_image_to_base64_data_url(image_input, max_dimension=max_dimension)
    messages: List[Dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    
    messages.append({
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": data_url}},
        ],
    })
    return messages


class LLMResponse(BaseModel):
    content: str
    provider: str
    model: str
    role: str
    latency_seconds: float
    cached: bool = False
    tokens_used: Dict[str, int] = {}


class ResilientLLMClient:
    """
    Unified LLM Client adhering to Hard Constraints:
    - Primary: Groq (free tier)
    - Fallback: OpenRouter (strictly :free models)
    - Small fast models for routing/grading, larger for generation
    - Automatic exponential backoff on 429/5xx
    - Disk cache for deterministic repetition
    """

    def __init__(self):
        self.groq_api_key = settings.env.GROQ_API_KEY
        self.openrouter_api_key = settings.env.OPENROUTER_API_KEY
        
        self.rate_tracker = RateLimitTracker()
        
        cache_cfg = settings.resilience_config
        cache_enabled = cache_cfg.get("cache_enabled", True)
        cache_ttl = cache_cfg.get("cache_ttl_seconds", 43200)
        cache_dir = settings.processed_data_dir / "llm_cache"
        self.cache = LLMCache(cache_dir=cache_dir, ttl_seconds=cache_ttl, enabled=cache_enabled)

        # Initialize Groq client if key present
        self._groq_client: Optional[Groq] = None
        if self.groq_api_key and not self.groq_api_key.startswith("gsk_your_"):
            try:
                self._groq_client = Groq(api_key=self.groq_api_key)
            except Exception as e:
                logger.warning(f"Could not initialize Groq SDK client: {e}")

    def get_model_for_role(self, provider: str, role: str) -> Optional[str]:
        """Resolve model name for a specific functional role and provider from models.yaml."""
        if provider == "groq":
            cfg = settings.groq_models
            if role == "vision":
                return cfg.get("vision_model")
            return cfg.get(f"{role}_model") or cfg.get("generation_model", "openai/gpt-oss-120b")
        else:  # openrouter
            cfg = settings.openrouter_models
            model = cfg.get(f"{role}_model") or cfg.get("generation_model", "google/gemma-4-31b-it:free")
            # HARD CONSTRAINT CHECK
            if model and not model.endswith(":free"):
                logger.error(f"Configured OpenRouter model '{model}' lacks ':free' suffix. Appending ':free'.")
                model = f"{model}:free"
            return model

    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        role: str = "generation",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        response_format: Optional[Dict[str, str]] = None,
    ) -> LLMResponse:
        """Execute chat completion with caching, primary provider attempt, and fallback."""
        start_time = time.time()
        resilience_cfg = settings.resilience_config
        default_temp = settings.groq_models.get("temperature", 0.1)
        temp = temperature if temperature is not None else default_temp
        tokens_limit = max_tokens or settings.groq_models.get("max_tokens", 1024)

        # 1. Check local cache
        cached = self.cache.get(role, messages, temp)
        if cached:
            return LLMResponse(
                content=cached["content"],
                provider=cached["provider"],
                model=cached["model"],
                role=role,
                latency_seconds=time.time() - start_time,
                cached=True,
                tokens_used=cached.get("tokens_used", {}),
            )

        # Determine candidate providers for this role
        if role == "vision" and not settings.groq_models.get("vision_model"):
            # Groq vision is disabled/null -> route directly to OpenRouter free vision model
            providers_to_try = [settings.fallback_provider]
            logger.info("Groq vision is null. Routing image request directly to OpenRouter free vision.")
        else:
            providers_to_try = [settings.primary_provider, settings.fallback_provider]

        last_exception = None

        for provider in providers_to_try:
            # Check rate limit cooldown
            if self.rate_tracker.is_cooling_down(provider):
                cooldown = self.rate_tracker.get_remaining_cooldown(provider)
                logger.warning(f"Provider '{provider}' is currently cooling down ({cooldown:.1f}s remaining). Skipping.")
                continue

            model_id = self.get_model_for_role(provider, role)
            if not model_id:
                logger.info(f"Provider '{provider}' has no model configured for role '{role}'. Skipping.")
                continue
            logger.info(f"Invoking {provider} [{role}] with model: {model_id}")

            try:
                content, token_stats = self._call_provider(
                    provider=provider,
                    model_id=model_id,
                    messages=messages,
                    temperature=temp,
                    max_tokens=tokens_limit,
                    response_format=response_format,
                )
                
                self.rate_tracker.record_success(provider)
                latency = time.time() - start_time

                # Save to cache
                self.cache.set(
                    role,
                    messages,
                    temp,
                    {"content": content, "provider": provider, "model": model_id, "tokens_used": token_stats},
                )

                return LLMResponse(
                    content=content,
                    provider=provider,
                    model=model_id,
                    role=role,
                    latency_seconds=latency,
                    cached=False,
                    tokens_used=token_stats,
                )

            except Exception as e:
                last_exception = e
                err_str = str(e).lower()
                is_rate_limit = "429" in err_str or "rate limit" in err_str
                
                if is_rate_limit:
                    self.rate_tracker.record_rate_limit(provider)
                else:
                    self.rate_tracker.record_error(provider)
                    
                logger.warning(f"Call to {provider} failed: {e}. Trying fallback if available.")

        # If all providers failed or keys not set
        raise RuntimeError(f"All LLM providers failed. Last error: {last_exception}")

    def _call_provider(
        self,
        provider: str,
        model_id: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
        response_format: Optional[Dict[str, str]] = None,
    ) -> tuple[str, Dict[str, int]]:
        """Direct call to either Groq or OpenRouter."""
        if provider == "groq":
            return self._call_groq(model_id, messages, temperature, max_tokens, response_format)
        elif provider == "openrouter":
            return self._call_openrouter(model_id, messages, temperature, max_tokens, response_format)
        else:
            raise ValueError(f"Unknown provider: {provider}")

    def _call_groq(
        self,
        model_id: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
        response_format: Optional[Dict[str, str]] = None,
    ) -> tuple[str, Dict[str, int]]:
        if not self.groq_api_key or self.groq_api_key.startswith("gsk_your_"):
            raise ValueError("GROQ_API_KEY is not configured.")

        # Use Groq client or fallback HTTP call
        client = self._groq_client or Groq(api_key=self.groq_api_key)
        kwargs: Dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format:
            kwargs["response_format"] = response_format

        completion = client.chat.completions.create(**kwargs)
        content = completion.choices[0].message.content or ""
        tokens = {
            "prompt_tokens": getattr(completion.usage, "prompt_tokens", 0),
            "completion_tokens": getattr(completion.usage, "completion_tokens", 0),
            "total_tokens": getattr(completion.usage, "total_tokens", 0),
        }
        return content, tokens

    def _call_openrouter(
        self,
        model_id: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
        response_format: Optional[Dict[str, str]] = None,
    ) -> tuple[str, Dict[str, int]]:
        if not self.openrouter_api_key or self.openrouter_api_key.startswith("sk-or-v1-your_"):
            raise ValueError("OPENROUTER_API_KEY is not configured.")

        # Verify hard constraint: :free suffix
        if not model_id.endswith(":free"):
            raise ValueError(f"Hard constraint violation: OpenRouter model '{model_id}' does not end with ':free'.")

        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.openrouter_api_key}",
            "HTTP-Referer": "https://krishirag.local",
            "X-Title": "KrishiRAG Farmer Advisor",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format:
            payload["response_format"] = response_format

        timeout_sec = settings.resilience_config.get("request_timeout_seconds", 30.0)
        with httpx.Client(timeout=timeout_sec) as client:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code != 200:
                raise RuntimeError(f"OpenRouter returned {resp.status_code}: {resp.text}")
            data = resp.json()
            content = data["choices"][0]["message"]["content"] or ""
            usage = data.get("usage", {})
            tokens = {
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            }
            return content, tokens

    def chat_structured(
        self,
        messages: List[Dict[str, str]],
        response_model: Type[T],
        role: str = "grading",
        temperature: float = 0.0,
    ) -> T:
        """Return structured response validated against a Pydantic schema."""
        schema_prompt = (
            f"\nYou must output in valid JSON format matching this schema:\n"
            f"{json.dumps(response_model.model_json_schema(), indent=2)}\n"
            f"Do not include markdown code fence formatting (```json) or conversational text. Return only the JSON object."
        )
        augmented_messages = [dict(m) for m in messages]
        # Ensure system prompt mentions JSON for Groq JSON mode compliance
        has_system = False
        for m in augmented_messages:
            if m["role"] == "system":
                has_system = True
                if "json" not in m["content"].lower():
                    m["content"] += " Respond with a valid JSON object."
                break
        if not has_system:
            augmented_messages.insert(0, {"role": "system", "content": "You are a helpful assistant. Respond with a valid JSON object."})

        # Append schema requirement to the last user message
        if augmented_messages and augmented_messages[-1]["role"] == "user":
            augmented_messages[-1]["content"] += "\n\n" + schema_prompt
        else:
            augmented_messages.append({"role": "user", "content": schema_prompt})

        resp = self.chat_completion(
            messages=augmented_messages,
            role=role,
            temperature=temperature,
            response_format={"type": "json_object"},
        )
        
        raw_text = resp.content.strip()
        # Clean potential markdown fences if present
        if raw_text.startswith("```json"):
            raw_text = raw_text[7:]
        if raw_text.startswith("```"):
            raw_text = raw_text[3:]
        if raw_text.endswith("```"):
            raw_text = raw_text[:-3]
        raw_text = raw_text.strip()

        parsed_json = json.loads(raw_text)
        return response_model.model_validate(parsed_json)

    def chat_vision(
        self,
        prompt: str,
        image_input: Union[str, bytes, Path, Image.Image],
        system_prompt: Optional[str] = None,
        temperature: float = 0.1,
        max_dimension: int = 1024,
    ) -> LLMResponse:
        """Diagnose or inspect crop leaf/plant images using Groq vision with OpenRouter free fallback."""
        messages = create_vision_messages(
            prompt=prompt,
            image_input=image_input,
            system_prompt=system_prompt,
            max_dimension=max_dimension,
        )
        return self.chat_completion(
            messages=messages,
            role="vision",
            temperature=temperature,
        )


_default_client: Optional[ResilientLLMClient] = None

def get_llm_client() -> ResilientLLMClient:
    global _default_client
    if _default_client is None:
        _default_client = ResilientLLMClient()
    return _default_client

