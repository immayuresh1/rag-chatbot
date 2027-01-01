"""Reciprocal rank fusion: merge rankings whose scores can't be compared.

A cosine of 0.6 and a BM25 score of 11 share no scale, so RRF looks only at positions. A
chunk earns 1 / (k + rank) from each list that holds it, and agreement between lists wins.
"""

from __future__ import annotations

from rag.types import Chunk, Hit


def reciprocal_rank_fusion(
    dense: list[tuple[Chunk, float]], sparse: list[tuple[Chunk, float]], k: int
) -> list[Hit]:
    hits: dict[str, Hit] = {}
    for rank, (chunk, score) in enumerate(dense, 1):
        hit = hits.setdefault(chunk.chunk_id, Hit(chunk))
        hit.dense_rank, hit.dense_score = rank, score
        hit.fused_score += 1 / (k + rank)
    for rank, (chunk, score) in enumerate(sparse, 1):
        hit = hits.setdefault(chunk.chunk_id, Hit(chunk))
        hit.sparse_rank, hit.sparse_score = rank, score
        hit.fused_score += 1 / (k + rank)
    return sorted(hits.values(), key=lambda h: -h.fused_score)
