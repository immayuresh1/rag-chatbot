"""Conversation memory, and turning a follow-up into a question that stands alone.

"And on Enterprise?" retrieves nothing useful by itself. Rewritten as "What is the uptime
commitment on Enterprise?" it can be embedded, searched and cached like any other question.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict

from pydantic import BaseModel

from rag.cache.kv import KV
from rag.config import Conversation, ModelTier
from rag.observability.trace import current_trace
from rag.providers.base import LLM, ProviderError
from rag.types import Turn

_DEPENDENT = re.compile(
    r"\b(it|its|that|this|those|these|they|them|same|ones?)\b|^(and|but|so|also|what about|"
    r"how about)\b",
    re.I,
)


class Standalone(BaseModel):
    question: str


class ConversationStore:
    """History stays on the server. If the client sent it, anyone could invent earlier
    answers and put words in the model's mouth."""

    def __init__(self, kv: KV, cfg: Conversation):
        self.kv, self.cfg = kv, cfg

    async def load(self, session_id: str) -> list[Turn]:
        raw = await self.kv.get(f"conv:{session_id}")
        return [Turn(**t) for t in json.loads(raw)] if raw else []

    async def append(self, session_id: str, history: list[Turn], turn: Turn) -> None:
        kept = [*history, turn][-self.cfg.max_turns :]
        raw = json.dumps([asdict(t) for t in kept]).encode()
        await self.kv.set(f"conv:{session_id}", raw, self.cfg.ttl_s)


class Rewriter:
    def __init__(self, llm: LLM, tier: ModelTier, prompt: str):
        self.llm, self.tier, self.prompt = llm, tier, prompt

    def needed(self, question: str, history: list[Turn]) -> bool:
        """Skip the model call when the question already stands alone: it saves a round trip."""
        return bool(history) and (len(question.split()) < 4 or bool(_DEPENDENT.search(question)))

    async def rewrite(self, question: str, history: list[Turn]) -> str:
        talk = "\n".join(f"User: {t.question}\nAssistant: {t.answer[:600]}" for t in history)
        user = f"<conversation>\n{talk}\n</conversation>\n\n<latest>\n{question}\n</latest>"
        try:
            result, usage = await self.llm.parse(self.tier, self.prompt, user, Standalone)
        except ProviderError:
            return f"{history[-1].question} {question}"  # crude, but it keeps the topic
        if trace := current_trace():
            trace.add_usage(usage)
        return result.question.strip() or question
