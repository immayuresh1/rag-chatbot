"""Second look at the shortlist. Retrieval compares two vectors made apart from each other;
a reranker reads the question and the passage together, which is slower and more precise."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel

from rag.config import ModelTier
from rag.observability.trace import current_trace
from rag.providers.base import LLM
from rag.text import terms
from rag.types import Hit


class Reranker(Protocol):
    async def score(self, question: str, hits: list[Hit]) -> list[float]: ...


class PassageScore(BaseModel):
    id: int
    score: float


class PassageScores(BaseModel):
    scores: list[PassageScore]


class LLMReranker:
    """Scores all passages in one call, which costs one round trip instead of N."""

    def __init__(self, llm: LLM, tier: ModelTier, prompt: str):
        self.llm, self.tier, self.prompt = llm, tier, prompt

    async def score(self, question: str, hits: list[Hit]) -> list[float]:
        passages = "\n\n".join(
            f'<passage id="{i}">\n{h.chunk.embed_text}\n</passage>' for i, h in enumerate(hits, 1)
        )
        user = f"<question>\n{question}\n</question>\n\n{passages}"
        result, usage = await self.llm.parse(self.tier, self.prompt, user, PassageScores)
        if trace := current_trace():
            trace.add_usage(usage)
        by_id = {s.id: max(0.0, min(10.0, s.score)) / 10 for s in result.scores}
        return [by_id.get(i, 0.0) for i in range(1, len(hits) + 1)]


class LexicalReranker:
    """Offline stand-in: the share of the question's words that the passage contains."""

    async def score(self, question: str, hits: list[Hit]) -> list[float]:
        wanted = set(terms(question))
        if not wanted:
            return [0.0] * len(hits)
        return [len(wanted & set(terms(h.chunk.embed_text))) / len(wanted) for h in hits]
