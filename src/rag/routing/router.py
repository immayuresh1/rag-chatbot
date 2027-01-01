"""Choose a model for each question, and another one when the first choice fails.

Most questions are simple look-ups that a small model answers well at about a tenth of the
price. The router scores how hard a question looks and sends only the hard ones to the
strong tier. It uses rules, which take microseconds and can be read; a trained classifier
can replace `score` later, with the eval set to prove that it is better.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Literal

from rag.config import Models, ModelTier, Routing

Tier = Literal["fast", "strong"]

_REASONING = re.compile(
    r"\b(compare|comparison|difference|versus|vs|why|explain|analy[sz]e|recommend|should (i|we)|"
    r"trade-?offs?|pros and cons|best|cheapest|calculate|step by step)\b",
    re.I,
)
_CONDITION = re.compile(r"\b(if|unless|when .+ then|assuming|suppose|given that)\b", re.I)
_SECOND_PART = re.compile(r"\?.+\?|,? and (what|how|when|which|who|why|is|are|does|do|can)\b", re.I)


@dataclass
class Route:
    tier: Tier
    score: float
    reasons: list[str]


class Breaker:
    """After several failures in a row, stop calling a model for a while, so that requests
    don't each wait for a timeout. One trial call after the cooldown decides what is next."""

    def __init__(self, failures: int, cooldown_s: float):
        self.limit, self.cooldown_s = failures, cooldown_s
        self._failures = 0
        self._opened_at = 0.0

    def available(self) -> bool:
        if self._failures < self.limit:
            return True
        if time.monotonic() - self._opened_at >= self.cooldown_s:
            self._opened_at = time.monotonic()  # let one trial through, hold the others
            return True
        return False

    def record(self, ok: bool) -> None:
        self._failures = 0 if ok else self._failures + 1
        if self._failures >= self.limit:
            self._opened_at = time.monotonic()


class Router:
    def __init__(self, cfg: Routing, models: Models):
        self.cfg = cfg
        self.tiers: dict[Tier, ModelTier] = {"fast": models.fast, "strong": models.strong}
        self.breakers: dict[Tier, Breaker] = {
            tier: Breaker(cfg.breaker_failures, cfg.breaker_cooldown_s) for tier in self.tiers
        }

    def route(self, question: str, top_dense: float, documents: int) -> Route:
        signals = [
            (0.35, bool(_REASONING.search(question)), "asks for reasoning or a comparison"),
            (0.30, bool(_SECOND_PART.search(question)), "has more than one part"),
            (0.20, bool(_CONDITION.search(question)), "has a condition"),
            (0.15, len(question.split()) > 25, "is long"),
            (0.15, documents >= 3, f"evidence is spread over {documents} documents"),
            (0.20, top_dense < self.cfg.weak_retrieval_score, "retrieval is weak"),
        ]
        score = round(min(1.0, sum(w for w, on, _ in signals if on)), 2)
        reasons = [why for _, on, why in signals if on] or ["looks like a simple look-up"]
        return Route("strong" if score >= self.cfg.strong_threshold else "fast", score, reasons)

    def attempts(self, first: Tier) -> list[Tier]:
        """The chosen tier, then the other one, without any whose breaker is open. If both
        are open, try the first choice anyway: a slim chance beats a certain error."""
        order: list[Tier] = [first, "strong" if first == "fast" else "fast"]
        return [t for t in order if self.breakers[t].available()] or [first]
