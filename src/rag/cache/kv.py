"""A small key-value store: Redis when it is configured, otherwise this process's memory."""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from typing import Protocol

from redis.asyncio import Redis
from redis.exceptions import RedisError

log = logging.getLogger("rag")


class KV(Protocol):
    async def get(self, key: str) -> bytes | None: ...
    async def set(self, key: str, value: bytes, ttl_s: int) -> None: ...
    async def increment(self, key: str, ttl_s: int) -> int: ...
    async def close(self) -> None: ...


class MemoryKV:
    """Least recently used entries go first. Not shared between processes."""

    def __init__(self, max_items: int = 20_000):
        self._items: OrderedDict[str, tuple[float, bytes]] = OrderedDict()
        self._max = max_items

    async def get(self, key: str) -> bytes | None:
        item = self._items.get(key)
        if item is None:
            return None
        if item[0] < time.monotonic():
            del self._items[key]
            return None
        self._items.move_to_end(key)
        return item[1]

    async def set(self, key: str, value: bytes, ttl_s: int) -> None:
        self._items[key] = (time.monotonic() + ttl_s, value)
        self._items.move_to_end(key)
        while len(self._items) > self._max:
            self._items.popitem(last=False)

    async def increment(self, key: str, ttl_s: int) -> int:
        current = int(await self.get(key) or 0) + 1
        expires = self._items[key][0] if current > 1 else time.monotonic() + ttl_s
        self._items[key] = (expires, str(current).encode())
        return current

    async def close(self) -> None:
        self._items.clear()


class RedisKV:
    """A cache must never take the app down, so Redis errors count as a miss."""

    def __init__(self, url: str):
        self._redis = Redis.from_url(url, socket_timeout=0.5, socket_connect_timeout=0.5)

    async def get(self, key: str) -> bytes | None:
        try:
            value = await self._redis.get(key)
            return value.encode() if isinstance(value, str) else value
        except RedisError as exc:
            log.warning("redis get failed", extra={"error": type(exc).__name__})
            return None

    async def set(self, key: str, value: bytes, ttl_s: int) -> None:
        try:
            await self._redis.set(key, value, ex=ttl_s)
        except RedisError as exc:
            log.warning("redis set failed", extra={"error": type(exc).__name__})

    async def increment(self, key: str, ttl_s: int) -> int:
        try:
            async with self._redis.pipeline(transaction=True) as pipe:
                pipe.incr(key)
                pipe.expire(key, ttl_s, nx=True)
                value, _ = await pipe.execute()
            return int(value)
        except RedisError as exc:
            log.warning("redis incr failed", extra={"error": type(exc).__name__})
            return 0

    async def close(self) -> None:
        await self._redis.aclose()
