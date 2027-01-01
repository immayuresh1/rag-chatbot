"""What the pipeline needs from a model vendor. Implement these three to add another one."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol, TypeVar

from pydantic import BaseModel

from rag.config import ModelTier
from rag.types import Usage

T = TypeVar("T", bound=BaseModel)


class ProviderError(Exception):
    """A model call failed after its own retries. The router reacts by trying the other tier."""


class Embedder(Protocol):
    async def embed(self, texts: list[str]) -> tuple[list[list[float]], Usage]: ...


class LLM(Protocol):
    def stream(self, tier: ModelTier, system: str, user: str) -> AsyncIterator[str | Usage]:
        """Yield text pieces, then exactly one Usage."""
        ...

    async def parse(
        self, tier: ModelTier, system: str, user: str, schema: type[T]
    ) -> tuple[T, Usage]: ...


class Moderator(Protocol):
    async def flagged(self, text: str) -> list[str]:
        """Return the harm categories that the text triggers, or an empty list."""
        ...
