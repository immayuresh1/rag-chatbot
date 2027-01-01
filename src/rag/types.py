"""Plain data types that move between the stages."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    updated: str = ""


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    position: int
    tokens: int
    embed_text: str  # what is embedded: the text, plus the contextual header if enabled


@dataclass
class Hit:
    """One retrieved chunk, with the score that each stage gave it."""

    chunk: Chunk
    dense_score: float | None = None
    dense_rank: int | None = None
    sparse_score: float | None = None
    sparse_rank: int | None = None
    fused_score: float = 0.0
    rerank_score: float | None = None


@dataclass
class Usage:
    model: str = ""
    input_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0


@dataclass
class Turn:
    question: str
    answer: str


@dataclass
class Verdict:
    """The result of one guardrail."""

    name: str
    passed: bool
    detail: str = ""
    score: float | None = None
    data: dict = field(default_factory=dict)
