"""Checks on the answer: leaks while it streams, citations and groundedness once it ends."""

from __future__ import annotations

import re
from typing import Protocol

from pydantic import BaseModel

from rag.config import ModelTier
from rag.guardrails.pii import redact
from rag.observability.trace import current_trace
from rag.providers.base import LLM
from rag.text import sentences, terms
from rag.types import Hit, Verdict

# After whitespace, once the next character is known, and not between groups of digits.
_SAFE_CUT = re.compile(r"(?<![\d)])\s(?=\S)|(?<=[\d)])\s(?=[^\s\d(])")
_CITATION = re.compile(r"\[(\d{1,2})\]")


class StreamScrubber:
    """Masks leaks in a live stream. Text is released only up to a safe cut, because half a
    secret can't be recognised yet. Emails, keys and the canary hold no spaces, so a cut
    after a space never splits them. Cards and phone numbers do, so a cut between two
    groups of digits is not allowed either."""

    def __init__(self, canary: str, allowed: str):
        self.canary, self.allowed = canary, allowed
        self._held = ""
        self.found: list[str] = []

    def _clean(self, text: str) -> str:
        if self.canary in text:
            self.found.append("CANARY")
            text = text.replace(self.canary, "[removed]")
        text, kinds = redact(text, self.allowed)
        self.found += kinds
        return text

    def push(self, piece: str) -> str:
        self._held += piece
        cut = 0
        for match in _SAFE_CUT.finditer(self._held):
            cut = match.end()
        out, self._held = self._held[:cut], self._held[cut:]
        return self._clean(out) if out else ""

    def flush(self) -> str:
        out, self._held = self._held, ""
        return self._clean(out) if out else ""


def check_citations(answer: str, sources: int) -> tuple[str, Verdict]:
    """Remove citations to sources that don't exist, and require at least one real one."""
    numbers = [int(n) for n in _CITATION.findall(answer)]
    invalid = {n for n in numbers if not 1 <= n <= sources}
    cleaned = _CITATION.sub(lambda m: "" if int(m.group(1)) in invalid else m.group(), answer)
    valid = set(numbers) - invalid
    detail = f"cites {sorted(valid)}" if valid else "cites nothing"
    if invalid:
        detail += f", removed {sorted(invalid)}"
    return cleaned, Verdict("citations", bool(valid), detail)


class Claim(BaseModel):
    claim: str
    supported: bool


class Claims(BaseModel):
    claims: list[Claim]


class GroundednessJudge(Protocol):
    async def judge(self, question: str, answer: str, hits: list[Hit]) -> tuple[float, list[str]]:
        """Return the supported share of claims, and the claims that are not supported."""
        ...


class LLMJudge:
    def __init__(self, llm: LLM, tier: ModelTier, prompt: str):
        self.llm, self.tier, self.prompt = llm, tier, prompt

    async def judge(self, question: str, answer: str, hits: list[Hit]) -> tuple[float, list[str]]:
        sources = "\n\n".join(f"[{i}] {h.chunk.embed_text}" for i, h in enumerate(hits, 1))
        user = (
            f"<sources>\n{sources}\n</sources>\n\n<question>\n{question}\n</question>\n\n"
            f"<answer>\n{answer}\n</answer>"
        )
        result, usage = await self.llm.parse(self.tier, self.prompt, user, Claims)
        if trace := current_trace():
            trace.add_usage(usage)
        if not result.claims:
            return 1.0, []
        unsupported = [c.claim for c in result.claims if not c.supported]
        return 1 - len(unsupported) / len(result.claims), unsupported


class LexicalJudge:
    """Offline stand-in: a sentence counts as supported when 60% of its words are in the
    sources. It catches invented content, but not a wrong number inside a known sentence."""

    async def judge(self, question: str, answer: str, hits: list[Hit]) -> tuple[float, list[str]]:
        known = {t for h in hits for t in terms(h.chunk.embed_text)}
        claims = [s for s in sentences(_CITATION.sub("", answer)) if terms(s)]
        unsupported = []
        for claim in claims:
            words = set(terms(claim))
            if len(words & known) / len(words) < 0.6:
                unsupported.append(claim)
        return (1 - len(unsupported) / len(claims) if claims else 1.0), unsupported
