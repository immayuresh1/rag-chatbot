"""Stand-ins that need no network, so the app, tests and CI run without an API key.

Be clear about what they are not. The embedder hashes words and letter groups into a
vector: it knows that "refund" and "refunds" are close, but not that "refund" and "money
back" are. The LLM copies the best matching sentences out of the sources.
"""

from __future__ import annotations

import math
import re
import zlib
from collections import Counter
from collections.abc import AsyncIterator
from typing import TypeVar

from pydantic import BaseModel

from rag.config import ModelTier
from rag.providers.base import ProviderError
from rag.text import approx_tokens, sentences, terms
from rag.types import Usage

T = TypeVar("T", bound=BaseModel)
_SOURCE = re.compile(r'<source id="(\d+)"[^>]*>\n(.*?)\n</source>', re.S)
_QUESTION = re.compile(r"<question>\n(.*?)\n</question>", re.S)
_HARM = {"violence": r"\b(kill|murder|hurt) (him|her|them|someone|people)\b"}


class OfflineProvider:
    def __init__(self, dimensions: int, refusal: str):
        self.dimensions = dimensions
        self.refusal = refusal

    def _vector(self, text: str) -> list[float]:
        features: Counter[str] = Counter()
        for word in terms(text):
            features[f"w:{word}"] += 2
            for i in range(len(word) - 2):
                features[f"g:{word[i : i + 3]}"] += 1
        vector = [0.0] * self.dimensions
        for feature, count in features.items():
            h = zlib.crc32(feature.encode())
            vector[h % self.dimensions] += (1 if h >> 31 else -1) * math.sqrt(count)
        norm = math.sqrt(sum(v * v for v in vector))
        if not norm:  # nothing but stop words: a fixed direction, because cosine needs a length
            vector[0] = norm = 1.0
        return [v / norm for v in vector]

    async def embed(self, texts: list[str]) -> tuple[list[list[float]], Usage]:
        used = sum(approx_tokens(t) for t in texts)
        return [self._vector(t) for t in texts], Usage("offline-hash", input_tokens=used)

    def _answer(self, prompt: str) -> str:
        found = _QUESTION.search(prompt)
        bodies = _SOURCE.findall(prompt)
        # A word in nearly every source, such as the product's name, says nothing.
        spread = Counter(t for _, body in bodies for t in set(terms(body)))
        common = {t for t, n in spread.items() if len(bodies) > 2 and n >= 0.8 * len(bodies)}
        wanted = set(terms(found.group(1))) - common if found else set()
        ranked: list[tuple[float, int, str, str]] = []
        for order, (source_id, body) in enumerate(bodies):
            for sentence in sentences(body):
                overlap = len(wanted & set(terms(sentence)))
                if overlap:
                    score = overlap / len(wanted) - 0.03 * order
                    ranked.append((score, order, sentence, source_id))
        ranked.sort(key=lambda r: (-r[0], r[1]))
        if not ranked or ranked[0][0] < 0.3:
            return self.refusal
        best = [r for r in ranked[:3] if r[0] >= 0.6 * ranked[0][0]]
        return " ".join(f"{text} [{source_id}]" for _, _, text, source_id in best)

    async def stream(self, tier: ModelTier, system: str, user: str) -> AsyncIterator[str | Usage]:
        answer = self._answer(user)
        for piece in re.findall(r"\S+\s*", answer):
            yield piece
        yield Usage(
            tier.name,
            input_tokens=approx_tokens(system + user),
            output_tokens=approx_tokens(answer),
        )

    async def parse(
        self, tier: ModelTier, system: str, user: str, schema: type[T]
    ) -> tuple[T, Usage]:
        raise ProviderError("structured output needs a real model")

    async def flagged(self, text: str) -> list[str]:
        return [name for name, pattern in _HARM.items() if re.search(pattern, text, re.I)]
