"""Builds every object once and wires them together. Nothing else creates a client."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from qdrant_client import AsyncQdrantClient

from rag.cache.answers import AnswerCache
from rag.cache.kv import KV, MemoryKV, RedisKV
from rag.config import Settings
from rag.embeddings.service import EmbeddingService
from rag.generation.conversation import ConversationStore, Rewriter
from rag.generation.prompts import Prompts
from rag.guardrails.output import GroundednessJudge, LexicalJudge, LLMJudge
from rag.ingestion.indexer import Indexer, IngestReport
from rag.pipeline import Pipeline
from rag.providers.offline import OfflineProvider
from rag.providers.openai_provider import OpenAIProvider, build_openai
from rag.retrieval.rerank import LexicalReranker, LLMReranker, Reranker
from rag.retrieval.retriever import Retriever
from rag.retrieval.store import ChunkStore
from rag.routing.router import Router
from rag.text import token_counter


@dataclass
class Container:
    settings: Settings
    provider: OpenAIProvider | OfflineProvider
    kv: KV
    qdrant: AsyncQdrantClient
    store: ChunkStore
    embeddings: EmbeddingService
    retriever: Retriever
    cache: AnswerCache
    indexer: Indexer
    pipeline: Pipeline
    count_tokens: Callable[[str], int]

    async def ingest(self) -> IngestReport:
        await self.cache.ensure()
        return await self.indexer.sync(self.settings.path(self.settings.corpus.path))

    async def close(self) -> None:
        await self.kv.close()
        await self.qdrant.close()
        if isinstance(self.provider, OpenAIProvider):
            await self.provider.client.close()


def build(
    settings: Settings, provider: OpenAIProvider | OfflineProvider | None = None
) -> Container:
    models = settings.models
    prompts = Prompts.load(settings.path("config/prompts"))
    if provider is None:
        provider = (
            OfflineProvider(models.embedding_dimensions, prompts.refusal)
            if settings.offline
            else build_openai(settings.openai_api_key.get_secret_value(), models)
        )
    reranker: Reranker
    judge: GroundednessJudge
    if settings.offline:
        reranker, judge = LexicalReranker(), LexicalJudge()
    else:
        reranker = LLMReranker(provider, models.utility, prompts.rerank)
        judge = LLMJudge(provider, models.utility, prompts.judge)

    kv: KV = RedisKV(settings.cache.redis_url) if settings.cache.redis_url else MemoryKV()
    url = settings.vector_store.url
    qdrant = AsyncQdrantClient(url=url, timeout=10) if url else AsyncQdrantClient(":memory:")
    name, size = models.embedding, models.embedding_dimensions
    count = token_counter(settings.offline)
    store = ChunkStore(qdrant, name, size)
    embeddings = EmbeddingService(provider, kv, name, size, settings.cache.embedding_ttl_s)
    retriever = Retriever(store, reranker, settings.retrieval)
    cache = AnswerCache(kv, qdrant, settings.cache, name, size)
    pipeline = Pipeline(
        settings=settings,
        prompts=prompts,
        llm=provider,
        moderator=provider,
        embeddings=embeddings,
        store=store,
        retriever=retriever,
        cache=cache,
        router=Router(settings.routing, models),
        judge=judge,
        rewriter=Rewriter(provider, models.utility, prompts.rewrite),
        conversations=ConversationStore(kv, settings.conversation),
    )
    indexer = Indexer(store, embeddings, settings.chunking, count)
    return Container(
        settings,
        provider,
        kv,
        qdrant,
        store,
        embeddings,
        retriever,
        cache,
        indexer,
        pipeline,
        count,
    )
