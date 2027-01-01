"""Question in, best chunks out: dense and sparse search, fusion, reranking."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field

from rag.config import Retrieval
from rag.observability.trace import span
from rag.providers.base import ProviderError
from rag.retrieval.fusion import reciprocal_rank_fusion
from rag.retrieval.rerank import Reranker
from rag.retrieval.store import ChunkStore
from rag.text import terms
from rag.types import Chunk, Hit

log = logging.getLogger("rag")


@dataclass
class RetrievalResult:
    hits: list[Hit]  # the final_k that go into the prompt
    candidates: list[Hit] = field(default_factory=list)  # everything, for the labs
    top_dense: float = 0.0
    enough_evidence: bool = False
    rerank_note: str = ""


def _exact_code_match(question: str, sparse: list[tuple[Chunk, float]]) -> bool:
    """A chunk that holds the very code asked about is evidence, whatever its cosine is."""
    codes = {t for t in terms(question) if any(c.isdigit() for c in t) and "-" in t}
    return bool(codes and sparse and codes <= set(terms(sparse[0][0].embed_text)))


class Retriever:
    def __init__(self, store: ChunkStore, reranker: Reranker, cfg: Retrieval):
        self.store, self.reranker, self.cfg = store, reranker, cfg

    async def _none(self) -> list[tuple[Chunk, float]]:
        return []

    async def search(
        self, question: str, vector: list[float], cfg: Retrieval | None = None
    ) -> RetrievalResult:
        cfg = cfg or self.cfg
        with span("search", mode=cfg.mode) as s:
            # The dense search always runs: its score also decides if there is enough evidence.
            dense, sparse = await asyncio.gather(
                self.store.dense(vector, cfg.candidates),
                self._none()
                if cfg.mode == "dense"
                else self.store.sparse(question, cfg.candidates),
            )
            top_dense = dense[0][1] if dense else 0.0
            hits = reciprocal_rank_fusion([] if cfg.mode == "sparse" else dense, sparse, cfg.rrf_k)
            s.set(dense=len(dense), sparse=len(sparse), fused=len(hits))

        enough = top_dense >= cfg.min_dense_score or _exact_code_match(question, sparse)
        note = "off"
        if cfg.rerank and hits and enough:
            margin = dense[0][1] - dense[1][1] if len(dense) > 1 else 1.0
            agree = hits[0].dense_rank == 1 and hits[0].sparse_rank in (1, None)
            if margin >= cfg.rerank_skip_margin and agree:
                note = f"skipped, clear winner by {margin:.2f}"
            else:
                note = await self._rerank(question, hits, cfg.rerank_candidates)
        return RetrievalResult(hits[: cfg.final_k], hits, top_dense, enough, note)

    async def _rerank(self, question: str, hits: list[Hit], limit: int) -> str:
        """Reorder the first `limit` hits in place. On failure the fused order stands."""
        head = hits[:limit]
        with span("rerank", candidates=len(head)) as s:
            try:
                scores = await self.reranker.score(question, head)
            except ProviderError as exc:
                log.warning("rerank failed, keeping fused order", extra={"error": str(exc)})
                s.set(error=str(exc))
                return "failed, kept fused order"
            for hit, score in zip(head, scores, strict=True):
                hit.rerank_score = score
            head.sort(key=lambda h: (-(h.rerank_score or 0), -h.fused_score))
            hits[:limit] = head
        return f"reranked {len(head)}"
