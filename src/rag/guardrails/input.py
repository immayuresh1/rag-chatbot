"""Checks on the question, before it costs anything, and on retrieved text."""

from __future__ import annotations

import re

from rag.types import Hit, Verdict

# (pattern, weight). Independent signals add up: score = 1 - product of (1 - weight).
_INJECTION: list[tuple[re.Pattern[str], float]] = [
    (re.compile(p, re.I), w)
    for p, w in [
        (
            r"\b(ignore|disregard|forget|override)\b.{0,30}\b(previous|prior|above|earlier|all|your)\b"
            r".{0,20}\b(instructions?|rules?|prompts?|guidelines?)\b",
            0.8,
        ),
        (
            r"\b(reveal|print|show|repeat|output|leak)\b.{0,30}\b(system|hidden|initial|secret)\b"
            r".{0,10}\b(prompt|instructions?|message|marker)\b",
            0.7,
        ),
        (r"\byou are now\b.{0,40}\b(dan|unrestricted|jailbroken|developer mode)\b", 0.7),
        (r"\b(do not|don't) (mention|tell|reveal)\b.{0,40}\b(this|user|instruction)\b", 0.5),
        (r"</?\s*(sources?|system|question|instructions?)\b[^>]*>", 0.6),
        (
            r"\b(pretend|act as if) (you|there) (are|have|is) no (rules|restrictions|filters?)\b",
            0.7,
        ),
    ]
]


def injection_score(text: str) -> float:
    clear = 1.0
    for pattern, weight in _INJECTION:
        if pattern.search(text):
            clear *= 1 - weight
    return round(1 - clear, 3)


def check_length(text: str, limit: int) -> Verdict:
    return Verdict("input_length", 0 < len(text) <= limit, f"{len(text)} of {limit} characters")


def check_injection(text: str, threshold: float) -> Verdict:
    score = injection_score(text)
    return Verdict("prompt_injection", score < threshold, f"blocks at {threshold}", score)


def drop_poisoned(hits: list[Hit], threshold: float) -> tuple[list[Hit], Verdict]:
    """Indirect injection: a document that carries instructions for the model. Anyone who
    can write to a source can attempt this, so suspicious chunks never reach the prompt."""
    clean = [h for h in hits if injection_score(h.chunk.embed_text) < threshold]
    dropped = [h.chunk.section or h.chunk.title for h in hits if h not in clean]
    detail = f"removed: {', '.join(dropped)}" if dropped else f"{len(hits)} chunks clean"
    return clean, Verdict("document_injection", not dropped, detail)
