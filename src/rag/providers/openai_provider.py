"""OpenAI implementation, on the Responses, Embeddings and Moderations APIs."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any, TypeVar

from openai import AsyncOpenAI, OpenAIError
from pydantic import BaseModel, ValidationError

from rag.config import Models, ModelTier
from rag.providers.base import ProviderError
from rag.types import Usage

T = TypeVar("T", bound=BaseModel)
EMBED_BATCH = 128  # texts per request: fewer round trips than one call per chunk
EMBED_CONCURRENCY = 4


def _usage(model: str, raw: Any) -> Usage:
    if raw is None:
        return Usage(model=model)
    details = raw.input_tokens_details
    return Usage(
        model=model,
        input_tokens=raw.input_tokens,
        cached_tokens=getattr(details, "cached_tokens", 0) or 0,
        cache_write_tokens=getattr(details, "cache_write_tokens", 0) or 0,
        output_tokens=raw.output_tokens,
    )


class OpenAIProvider:
    """Embedder, LLM and Moderator in one client, so that they share a connection pool."""

    def __init__(self, client: AsyncOpenAI, models: Models):
        self.client = client
        self.models = models
        self._embed_slots = asyncio.Semaphore(EMBED_CONCURRENCY)

    def _common(self, tier: ModelTier) -> dict[str, Any]:
        return {
            "model": tier.name,
            "reasoning": {"effort": tier.effort},
            "max_output_tokens": tier.max_output_tokens,
            "prompt_cache_options": {"mode": self.models.prompt_cache_mode},
            "store": False,  # do not keep user questions on the vendor's side
        }

    async def embed(self, texts: list[str]) -> tuple[list[list[float]], Usage]:
        async def one(batch: list[str]) -> tuple[list[list[float]], int]:
            async with self._embed_slots:
                res = await self.client.embeddings.create(
                    model=self.models.embedding,
                    input=batch,
                    dimensions=self.models.embedding_dimensions,
                )
            rows = sorted(res.data, key=lambda d: d.index)
            return [list(r.embedding) for r in rows], res.usage.prompt_tokens

        batches = [texts[i : i + EMBED_BATCH] for i in range(0, len(texts), EMBED_BATCH)]
        try:
            results = await asyncio.gather(*(one(b) for b in batches))
        except OpenAIError as exc:
            raise ProviderError(f"embedding failed: {type(exc).__name__}") from exc
        vectors = [v for rows, _ in results for v in rows]
        tokens = sum(t for _, t in results)
        return vectors, Usage(model=self.models.embedding, input_tokens=tokens)

    async def stream(self, tier: ModelTier, system: str, user: str) -> AsyncIterator[str | Usage]:
        try:
            events = await self.client.responses.create(
                instructions=system, input=user, stream=True, **self._common(tier)
            )
            finished = False
            async with events:
                async for event in events:
                    if event.type in ("response.output_text.delta", "response.refusal.delta"):
                        yield event.delta
                    elif event.type in ("response.completed", "response.incomplete"):
                        # "incomplete" means the output limit was hit: keep the text we have.
                        finished = True
                        yield _usage(tier.name, event.response.usage)
                    elif event.type in ("response.failed", "error"):
                        raise ProviderError(f"{tier.name} failed while generating")
            if not finished:
                raise ProviderError(f"{tier.name} closed the stream early")
        except OpenAIError as exc:
            raise ProviderError(f"{tier.name}: {type(exc).__name__}") from exc

    async def parse(
        self, tier: ModelTier, system: str, user: str, schema: type[T]
    ) -> tuple[T, Usage]:
        try:
            res = await self.client.responses.parse(
                instructions=system, input=user, text_format=schema, **self._common(tier)
            )
        except (OpenAIError, ValidationError) as exc:  # ValidationError: output was cut off
            raise ProviderError(f"{tier.name}: {type(exc).__name__}") from exc
        if res.output_parsed is None:
            raise ProviderError(f"{tier.name} returned no structured output")
        return res.output_parsed, _usage(tier.name, res.usage)

    async def flagged(self, text: str) -> list[str]:
        try:
            res = await self.client.moderations.create(model=self.models.moderation, input=text)
        except OpenAIError as exc:
            raise ProviderError(f"moderation: {type(exc).__name__}") from exc
        result = res.results[0]
        if not result.flagged:
            return []
        return [name for name, hit in result.categories.model_dump().items() if hit]


def build_openai(api_key: str, models: Models) -> OpenAIProvider:
    client = AsyncOpenAI(
        api_key=api_key, timeout=models.request_timeout_s, max_retries=models.max_retries
    )
    return OpenAIProvider(client, models)
