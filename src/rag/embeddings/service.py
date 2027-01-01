"""Embeddings with a cache in front. The same text and model always give the same vector,
so a vector never needs to be paid for twice."""

from __future__ import annotations

import hashlib

import numpy as np

from rag.cache.kv import KV
from rag.observability.trace import current_trace
from rag.providers.base import Embedder


class EmbeddingService:
    def __init__(self, embedder: Embedder, kv: KV, model: str, dimensions: int, ttl_s: int):
        self.embedder = embedder
        self.kv = kv
        self.prefix = f"emb:{model}:{dimensions}:"
        self.ttl_s = ttl_s

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        keys = [self.prefix + hashlib.sha256(t.encode()).hexdigest() for t in texts]
        out: list[list[float] | None] = []
        for key in keys:
            raw = await self.kv.get(key)
            out.append(None if raw is None else np.frombuffer(raw, np.float32).tolist())
        missing = [i for i, vector in enumerate(out) if vector is None]
        trace = current_trace()
        if trace:
            trace.note("embedding_cache", "hit" if not missing else "miss")
        if missing:
            vectors, usage = await self.embedder.embed([texts[i] for i in missing])
            if trace:
                trace.add_usage(usage)
            for i, vector in zip(missing, vectors, strict=True):
                out[i] = vector
                await self.kv.set(keys[i], np.asarray(vector, np.float32).tobytes(), self.ttl_s)
        return [vector for vector in out if vector is not None]

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_documents([text]))[0]
