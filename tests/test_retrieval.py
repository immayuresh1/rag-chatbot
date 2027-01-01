import pytest

from rag.providers.base import ProviderError
from rag.retrieval.fusion import reciprocal_rank_fusion
from rag.types import Chunk


def chunk(name):
    return Chunk(name, "d", "D", "", name, 0, 1, name)


def test_fusion_rewards_agreement():
    a, b, c = chunk("a"), chunk("b"), chunk("c")
    hits = reciprocal_rank_fusion([(a, 0.9), (b, 0.8)], [(c, 12.0), (b, 9.0)], 60)
    assert hits[0].chunk is b
    assert hits[0].fused_score == pytest.approx(2 / 62)
    assert (hits[0].dense_rank, hits[0].sparse_rank) == (2, 2)


async def test_codes_are_found_by_bm25(make):
    c = await make()
    texts = [h.text for h, _ in await c.store.sparse("TS-3007", 3)]
    assert "changed between reading" in texts[0]


async def test_failed_reranker_keeps_the_fused_order(make):
    c = await make()

    class Broken:
        async def score(self, question, hits):
            raise ProviderError("down")

    c.retriever.reranker = Broken()
    question = "How long are backups kept on Starter?"
    found = await c.retriever.search(question, await c.embeddings.embed_query(question))
    scores = [h.fused_score for h in found.candidates]
    assert found.hits and scores == sorted(scores, reverse=True)
    assert "failed" in found.rerank_note
