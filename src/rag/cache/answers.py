"""Two layers of answer cache.

exact     same words (after normalising): a key lookup.
semantic  same meaning: the nearest earlier question in vector space, if it is near enough.

The danger of the semantic layer is a wrong hit. "How much is the Team plan?" and "How
much is the Starter plan?" are close neighbours with different answers, and a confident
wrong answer is worse than a slow one. So a hit must also pass `same_intent`.

Entries live in a scope made of the corpus version, the prompt version and the settings.
Change any of them and old answers are out of reach, with nothing to clear by hand.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from typing import Any

from qdrant_client import AsyncQdrantClient
from qdrant_client import models as q

from rag.cache.kv import KV
from rag.config import CacheConfig
from rag.retrieval.store import collection_suffix
from rag.text import WORD, stem

log = logging.getLogger("rag")
_NEGATIONS = {"not", "no", "never", "without", "except", "cannot", "can't", "isn't", "don't"}


def normalize(question: str) -> str:
    return " ".join(question.lower().split()).rstrip("?!. ")


def same_intent(a: str, b: str, contrast_terms: list[list[str]]) -> tuple[bool, str]:
    """Reject pairs that an embedding calls similar although they ask for different things."""
    words_a, words_b = set(WORD.findall(a.lower())), set(WORD.findall(b.lower()))
    if {w for w in words_a if any(c.isdigit() for c in w)} != {
        w for w in words_b if any(c.isdigit() for c in w)
    }:
        return False, "different numbers or codes"
    negative = [bool(_NEGATIONS & set(text.lower().split())) for text in (a, b)]
    if negative[0] != negative[1]:
        return False, "only one is negative"
    stems_a, stems_b = {stem(w) for w in words_a}, {stem(w) for w in words_b}
    for group in contrast_terms:
        group_stems = {stem(w) for w in group}
        if stems_a & group_stems != stems_b & group_stems:
            return False, "different " + "/".join(group)
    return True, ""


class AnswerCache:
    def __init__(
        self, kv: KV, qdrant: AsyncQdrantClient, cfg: CacheConfig, model: str, dimensions: int
    ):
        self.kv, self.qdrant, self.cfg = kv, qdrant, cfg
        self.dimensions = dimensions
        self.name = f"answers-{collection_suffix(model, dimensions)}"

    async def ensure(self) -> None:
        if not await self.qdrant.collection_exists(self.name):
            await self.qdrant.create_collection(
                self.name,
                vectors_config=q.VectorParams(size=self.dimensions, distance=q.Distance.COSINE),
            )
            await self.qdrant.create_payload_index(self.name, "scope", q.PayloadSchemaType.KEYWORD)
        # Expired entries are never returned; this frees their space.
        expired = q.FieldCondition(key="expires_at", range=q.Range(lt=time.time()))
        await self.qdrant.delete(
            self.name, q.FilterSelector(filter=q.Filter(must=[expired])), wait=True
        )

    def _key(self, scope: str, question: str) -> str:
        digest = hashlib.sha256(f"{scope}|{normalize(question)}".encode()).hexdigest()
        return f"answer:{digest}"

    async def get_exact(self, scope: str, question: str) -> dict[str, Any] | None:
        raw = await self.kv.get(self._key(scope, question))
        return json.loads(raw) if raw else None

    async def get_semantic(
        self, scope: str, question: str, vector: list[float]
    ) -> tuple[dict[str, Any] | None, str]:
        """Return (entry, note). The note explains a hit, a miss or a near miss."""
        alive = q.Filter(
            must=[
                q.FieldCondition(key="scope", match=q.MatchValue(value=scope)),
                q.FieldCondition(key="expires_at", range=q.Range(gt=time.time())),
            ]
        )
        try:
            res = await self.qdrant.query_points(
                self.name, query=vector, query_filter=alive, limit=3
            )
        except Exception as exc:  # the cache is optional, whatever goes wrong inside it
            log.warning("semantic cache read failed", extra={"error": type(exc).__name__})
            return None, "unavailable"
        note = "no earlier question is close"
        for i, point in enumerate(res.points):
            payload = point.payload or {}
            near = f'{point.score:.3f} to "{payload["question"]}"'
            if point.score < self.cfg.semantic_threshold:
                return None, note if i else f"nearest is {near}, below the threshold"
            ok, why = same_intent(question, payload["question"], self.cfg.contrast_terms)
            if ok:
                return json.loads(payload["entry"]), near
            note = f"{near} rejected: {why}"
        return None, note

    async def put(
        self, scope: str, question: str, vector: list[float], entry: dict[str, Any]
    ) -> None:
        raw = json.dumps(entry)
        await self.kv.set(self._key(scope, question), raw.encode(), self.cfg.answer_ttl_s)
        if not self.cfg.semantic_enabled:
            return
        payload = {
            "scope": scope,
            "question": question,
            "entry": raw,
            "expires_at": time.time() + self.cfg.answer_ttl_s,
        }
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, self._key(scope, question)))
        try:
            await self.qdrant.upsert(
                self.name, [q.PointStruct(id=point_id, vector=vector, payload=payload)]
            )
        except Exception as exc:
            log.warning("semantic cache write failed", extra={"error": type(exc).__name__})
