"""The prompt cache: in this process, or shared by every worker through Redis.

An identical prompt sent twice costs a full inference pass the second time, which
on CPU-hosted local models is measured in seconds. Caching the response makes the
repeat free.

Two design points worth stating plainly:

* **The key is the fully-augmented payload** that would be sent to the backend —
  after model aliasing and after RAG context injection. Keying on the client's raw
  body instead would let a cache hit serve a response built from stale memory
  context.
* **Caching makes sampling deterministic.** Two identical requests at
  ``temperature=0.8`` are *supposed* to produce different completions; a cache
  returns the first one twice. That is a real semantic change, which is why the
  cache is opt-in (``LOCALGATE_CACHE_ENABLED=true``) rather than on by default.

``PromptCache`` holds its entries in this process, so several workers have as many
independent caches: correct, just less effective. With ``LOCALGATE_REDIS_URL`` set,
``RedisPromptCache`` takes its place and they share one.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from typing import Any

from localgate.core.logging import get_logger
from localgate.core.shared_limits import redis_client

logger = get_logger("localgate")

#: Longest wait for Redis, in seconds. A cache slower than that saves nothing.
_REDIS_TIMEOUT = 1.0


def cache_key(payload: dict[str, Any]) -> str:
    """A stable digest of the outgoing backend payload.

    ``sort_keys`` matters: two dicts equal in content but built in a different
    order must produce the same key, or the cache would miss on every request.
    ``stream`` is excluded because a streamed and a non-streamed request for the
    same prompt yield the same content, just framed differently.
    """
    material = {k: v for k, v in payload.items() if k != "stream"}
    encoded = json.dumps(material, sort_keys=True, default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


class PromptCache:
    """A bounded, TTL-expiring LRU cache of chat completions."""

    def __init__(self, max_entries: int = 512, ttl_seconds: int = 300) -> None:
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._entries: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    async def get(self, key: str) -> dict[str, Any] | None:
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None

        stored_at, value = entry
        if self.ttl_seconds and (time.monotonic() - stored_at) > self.ttl_seconds:
            del self._entries[key]
            self.misses += 1
            return None

        self._entries.move_to_end(key)  # refresh recency
        self.hits += 1
        return value

    async def set(self, key: str, value: dict[str, Any]) -> None:
        self._entries[key] = (time.monotonic(), value)
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)  # evict least recently used

    def clear(self) -> None:
        self._entries.clear()
        self.hits = 0
        self.misses = 0

    def stats(self) -> dict[str, int | float]:
        return {
            "entries": len(self._entries),
            "max_entries": self.max_entries,
            "ttl_seconds": self.ttl_seconds,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": _hit_rate(self.hits, self.misses),
        }


class RedisPromptCache:
    """The same cache kept in Redis, where every worker finds it.

    Redis expires the entries, and its own ``maxmemory`` bounds them. The cache only ever
    saves work, so a Redis that is down, slow or full makes a miss, never an error.
    """

    def __init__(self, url: str, ttl_seconds: int = 300, prefix: str = "localgate:cache:") -> None:
        from redis.asyncio.retry import Retry  # noqa: PLC0415 — an optional extra
        from redis.backoff import NoBackoff  # noqa: PLC0415

        self.redis = redis_client(
            url,
            socket_timeout=_REDIS_TIMEOUT,
            socket_connect_timeout=_REDIS_TIMEOUT,
            retry=Retry(NoBackoff(), 0),
        )
        self.ttl_seconds = ttl_seconds
        self.prefix = prefix
        self.hits = 0
        self.misses = 0

    async def get(self, key: str) -> dict[str, Any] | None:
        value: dict[str, Any] | None = None
        try:
            stored = await self.redis.get(self.prefix + key)
            if stored is not None:
                value = json.loads(stored)
        except Exception as exc:  # noqa: BLE001 — the request goes on without the cache
            logger.warning("cache_unavailable", error=str(exc))
        if value is None:
            self.misses += 1
        else:
            self.hits += 1
        return value

    async def set(self, key: str, value: dict[str, Any]) -> None:
        try:
            # ``ex=None`` keeps the entry until Redis evicts it.
            await self.redis.set(self.prefix + key, json.dumps(value), ex=self.ttl_seconds or None)
        except Exception as exc:  # noqa: BLE001 — the reply is already there
            logger.warning("cache_unavailable", error=str(exc))

    def stats(self) -> dict[str, int | float]:
        """Lookups of this worker. How many entries there are, only Redis knows."""
        return {
            "shared": True,
            "ttl_seconds": self.ttl_seconds,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": _hit_rate(self.hits, self.misses),
        }

    async def aclose(self) -> None:
        await self.redis.aclose()


def _hit_rate(hits: int, misses: int) -> float:
    return round(hits / (hits + misses), 4) if hits + misses else 0.0
