from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional
import diskcache

logger = logging.getLogger("krishi.llm.resilience")


class RateLimitTracker:
    """Tracks rate limits and cooldowns per provider."""

    def __init__(self):
        # provider -> unix timestamp when cooldown expires
        self._cooldowns: Dict[str, float] = {}
        # provider -> consecutive error count
        self._consecutive_errors: Dict[str, int] = {}

    def is_cooling_down(self, provider: str) -> bool:
        cooldown_until = self._cooldowns.get(provider, 0.0)
        return time.time() < cooldown_until

    def get_remaining_cooldown(self, provider: str) -> float:
        return max(0.0, self._cooldowns.get(provider, 0.0) - time.time())

    def record_success(self, provider: str):
        self._consecutive_errors[provider] = 0
        self._cooldowns.pop(provider, None)

    def record_rate_limit(self, provider: str, retry_after: Optional[float] = None, base_delay: float = 5.0):
        errors = self._consecutive_errors.get(provider, 0) + 1
        self._consecutive_errors[provider] = errors
        
        # Exponential backoff with capped max cooldown
        if retry_after is not None and retry_after > 0:
            duration = retry_after
        else:
            duration = min(60.0, base_delay * (2 ** (errors - 1)))
            
        self._cooldowns[provider] = time.time() + duration
        logger.warning(
            f"Provider '{provider}' rate limited. Setting cooldown for {duration:.1f}s "
            f"(consecutive errors: {errors})."
        )

    def record_error(self, provider: str, base_delay: float = 3.0):
        errors = self._consecutive_errors.get(provider, 0) + 1
        self._consecutive_errors[provider] = errors
        duration = min(30.0, base_delay * (1.5 ** (errors - 1)))
        self._cooldowns[provider] = time.time() + duration
        logger.warning(f"Provider '{provider}' error recorded. Cooldown for {duration:.1f}s.")


class LLMCache:
    """Persistent local cache for LLM queries using diskcache."""

    def __init__(self, cache_dir: Path, ttl_seconds: int = 43200, enabled: bool = True):
        self.enabled = enabled
        self.ttl = ttl_seconds
        if enabled:
            cache_dir.mkdir(parents=True, exist_ok=True)
            self._cache = diskcache.Cache(str(cache_dir))
        else:
            self._cache = None

    def _make_key(self, role: str, messages: list, temperature: float) -> str:
        data = {
            "role": role,
            "messages": messages,
            "temperature": round(temperature, 2),
        }
        serialized = json.dumps(data, sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def get(self, role: str, messages: list, temperature: float) -> Optional[Dict[str, Any]]:
        if not self.enabled or self._cache is None:
            return None
        key = self._make_key(role, messages, temperature)
        val = self._cache.get(key)
        if val:
            logger.debug(f"LLM cache HIT for key {key[:8]}")
            return val
        return None

    def set(self, role: str, messages: list, temperature: float, response_data: Dict[str, Any]):
        if not self.enabled or self._cache is None:
            return
        key = self._make_key(role, messages, temperature)
        self._cache.set(key, response_data, expire=self.ttl)
        logger.debug(f"LLM cache SET for key {key[:8]} (TTL: {self.ttl}s)")

    def clear(self):
        if self._cache is not None:
            self._cache.clear()
