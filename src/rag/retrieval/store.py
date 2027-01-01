"""Chunks in Qdrant, each with a dense and a sparse vector."""

from __future__ import annotations

import re
import time
import zlib
from dataclasses import asdict, fields

from qdrant_client import AsyncQdrantClient
from qdrant_client import models as q

from rag.retrieval.sparse import encode_document, encode_query
from rag.types import Chunk

META = "rag_meta"
_CHUNK_FIELDS = [f.name for f in fields(Chunk)]


def collection_suffix(model: str, dimensions: int) -> str:
    """Vectors from different models can't be compared, so each model has its collections."""
    return f"{re.sub(r'[^a-z0-9]+', '-', model.lower())}-{dimensions}"


class ChunkStore:
    def __init__(self, client: AsyncQdrantClient, model: str, dimensions: int):
        self.client = client
        self.dimensions = dimensions
        self.name = f"chunks-{collection_suffix(model, dimensions)}"
        self._version: tuple[float, str] | None = None

    async def ensure(self) -> None:
        if not await self.client.collection_exists(self.name):
            await self.client.create_collection(
                self.name,
                vectors_config={
                    "dense": q.VectorParams(size=self.dimensions, distance=q.Distance.COSINE)
                },
                sparse_vectors_config={"sparse": q.SparseVectorParams(modifier=q.Modifier.IDF)},
            )
            await self.client.create_payload_index(self.name, "doc_id", q.PayloadSchemaType.KEYWORD)
        if not await self.client.collection_exists(META):
            await self.client.create_collection(
                META, vectors_config=q.VectorParams(size=1, distance=q.Distance.DOT)
            )

    async def upsert(self, chunks: list[Chunk], vectors: list[list[float]], doc_hash: str) -> None:
        points = [
            q.PointStruct(
                id=chunk.chunk_id,
                vector={"dense": vector, "sparse": encode_document(chunk.embed_text)},
                payload=asdict(chunk) | {"doc_hash": doc_hash, "doc_chunks": len(chunks)},
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        for start in range(0, len(points), 128):
            await self.client.upsert(self.name, points[start : start + 128], wait=True)

    async def delete_stale(self, doc_id: str, keep: set[str]) -> None:
        """Delete this document's chunks, except the ones to keep."""
        condition = q.Filter(
            must=[q.FieldCondition(key="doc_id", match=q.MatchValue(value=doc_id))],
            must_not=[q.HasIdCondition(has_id=list(keep))] if keep else None,
        )
        await self.client.delete(self.name, q.FilterSelector(filter=condition), wait=True)

    async def document_hashes(self) -> dict[str, str]:
        """The content hash of each indexed document. It is "" for a document whose last
        write was interrupted (mixed hashes or missing chunks), so that it is redone."""
        found: dict[str, list[tuple[str, int]]] = {}
        offset = None
        while True:
            points, offset = await self.client.scroll(
                self.name,
                limit=1000,
                offset=offset,
                with_payload=["doc_id", "doc_hash", "doc_chunks"],
            )
            for point in points:
                p = point.payload or {}
                found.setdefault(p["doc_id"], []).append((p["doc_hash"], p["doc_chunks"]))
            if offset is None:
                break
        return {
            doc_id: marks[0][0] if len(set(marks)) == 1 and len(marks) == marks[0][1] else ""
            for doc_id, marks in found.items()
        }

    def _version_id(self) -> int:
        return zlib.crc32(self.name.encode())

    async def set_version(self, version: str) -> None:
        point = q.PointStruct(id=self._version_id(), vector=[1.0], payload={"version": version})
        await self.client.upsert(META, [point], wait=True)
        self._version = None

    async def version(self) -> str:
        """The fingerprint of the indexed corpus. Kept for 5 seconds, then read again, so
        other replicas notice a re-index quickly."""
        if self._version and time.monotonic() - self._version[0] < 5:
            return self._version[1]
        points = await self.client.retrieve(META, [self._version_id()])
        version = (points[0].payload or {}).get("version", "") if points else ""
        self._version = (time.monotonic(), version)
        return version

    async def count(self) -> int:
        return (await self.client.count(self.name)).count

    async def _search(self, query, using: str, limit: int) -> list[tuple[Chunk, float]]:
        res = await self.client.query_points(self.name, query=query, using=using, limit=limit)
        out = []
        for point in res.points:
            payload = point.payload or {}
            out.append((Chunk(**{name: payload[name] for name in _CHUNK_FIELDS}), point.score))
        return out

    async def dense(self, vector: list[float], limit: int) -> list[tuple[Chunk, float]]:
        return await self._search(vector, "dense", limit)

    async def sparse(self, text: str, limit: int) -> list[tuple[Chunk, float]]:
        query = encode_query(text)
        return await self._search(query, "sparse", limit) if query.indices else []
