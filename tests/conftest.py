import pytest

from rag.config import load_settings
from rag.container import build
from rag.providers.offline import OfflineProvider
from rag.types import Usage


class ScriptedProvider(OfflineProvider):
    """The offline provider, with answers and failures that a test decides."""

    def __init__(self, **kwargs):
        super().__init__(1024, "I couldn't find that in the documents I have.")
        self.answers = kwargs.get("answers", {})  # model name -> text, or an exception
        self.calls: list[str] = []
        self.prompts: list[tuple[str, str]] = []
        self.moderation = kwargs.get("moderation")

    async def stream(self, tier, system, user):
        self.calls.append(tier.name)
        self.prompts.append((system, user))
        answer = self.answers.get(tier.name)
        if answer is None:
            async for piece in super().stream(tier, system, user):
                yield piece
            return
        text, error = answer if isinstance(answer, tuple) else (answer, None)
        if callable(text):
            text = text(system)
        for i in range(0, len(text), 3):
            yield text[i : i + 3]
        if error:
            raise error
        yield Usage(tier.name, input_tokens=10, output_tokens=5)

    async def flagged(self, text):
        if isinstance(self.moderation, Exception):
            raise self.moderation
        return self.moderation or []


@pytest.fixture
def make():
    """Build an indexed container: await make({"RAG__...": "..."}, answers={...})"""
    built = []

    async def _make(env=None, **script):
        c = build(load_settings(env or {}), ScriptedProvider(**script))
        await c.ingest()
        built.append(c)
        return c

    yield _make


@pytest.fixture
def ask():
    async def _ask(c, question, session=None, **kwargs):
        events = []

        async def emit(event):
            events.append(event)

        result = await c.pipeline.run(question, session, emit, **kwargs)
        return result, events

    return _ask
