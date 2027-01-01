"""One Trace per question. The same spans feed three readers: the UI's timeline, the
Prometheus histograms, and OpenTelemetry (Jaeger, Tempo, Datadog and so on)."""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from opentelemetry import trace as otel

from rag.config import Price
from rag.observability import metrics
from rag.types import Usage, Verdict

_tracer = otel.get_tracer("rag")
# Notes that quote the user. They reach logs and exported traces only with log_content.
CONTENT_NOTES = frozenset({"standalone_question", "cache_note", "unsupported_claims"})
_current: ContextVar[Trace | None] = ContextVar("rag_trace", default=None)


def cost_usd(usage: Usage, price: Price | None) -> float:
    if price is None:
        return 0.0
    plain = max(0, usage.input_tokens - usage.cached_tokens - usage.cache_write_tokens)
    return (
        plain * price.input
        + usage.cached_tokens * price.cached_input
        + usage.cache_write_tokens * price.cache_write
        + usage.output_tokens * price.output
    ) / 1_000_000


@dataclass
class Span:
    name: str
    start_ms: float
    duration_ms: float = 0.0
    attrs: dict[str, Any] = field(default_factory=dict)

    def set(self, **attrs: Any) -> None:
        self.attrs.update(attrs)


@dataclass
class Trace:
    pricing: dict[str, Price]
    log_content: bool = False
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    started: float = field(default_factory=time.perf_counter)
    spans: list[Span] = field(default_factory=list)
    notes: dict[str, Any] = field(default_factory=dict)
    verdicts: list[Verdict] = field(default_factory=list)
    usage: dict[str, Usage] = field(default_factory=dict)
    cost: float = 0.0
    first_token_ms: float | None = None

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.started) * 1000

    def safe_notes(self) -> dict[str, Any]:
        return {k: v for k, v in self.notes.items() if self.log_content or k not in CONTENT_NOTES}

    def note(self, key: str, value: Any) -> None:
        self.notes[key] = value

    def verdict(self, verdict: Verdict) -> Verdict:
        self.verdicts.append(verdict)
        metrics.GUARDRAIL.labels(verdict.name, "pass" if verdict.passed else "fail").inc()
        return verdict

    def add_usage(self, usage: Usage) -> None:
        total = self.usage.setdefault(usage.model, Usage(usage.model))
        for kind in ("input_tokens", "cached_tokens", "cache_write_tokens", "output_tokens"):
            amount = getattr(usage, kind)
            setattr(total, kind, getattr(total, kind) + amount)
            metrics.TOKENS.labels(usage.model, kind).inc(amount)
        cost = cost_usd(usage, self.pricing.get(usage.model))
        self.cost += cost
        metrics.COST.labels(usage.model).inc(cost)

    def mark_first_token(self) -> None:
        if self.first_token_ms is None:
            self.first_token_ms = self.elapsed_ms()
            metrics.FIRST_TOKEN.observe(self.first_token_ms / 1000)

    def as_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "total_ms": round(self.elapsed_ms(), 1),
            "first_token_ms": self.first_token_ms and round(self.first_token_ms, 1),
            "cost_usd": self.cost,
            "spans": [
                {
                    "name": s.name,
                    "start_ms": round(s.start_ms, 2),
                    "duration_ms": round(s.duration_ms, 2),
                    "attrs": s.attrs,
                }
                for s in sorted(self.spans, key=lambda s: s.start_ms)
            ],
            "notes": self.notes,
            "verdicts": [vars(v) for v in self.verdicts],
            "usage": [vars(u) for u in self.usage.values()],
        }


def current_trace() -> Trace | None:
    return _current.get()


@contextmanager
def use_trace(trace: Trace) -> Iterator[Trace]:
    token = _current.set(trace)
    try:
        with _tracer.start_as_current_span("rag.request") as root:
            root.set_attribute("rag.request_id", trace.request_id)
            yield trace
            root.set_attribute("rag.cost_usd", trace.cost)
            for key, value in trace.safe_notes().items():
                root.set_attribute(f"rag.{key}", str(value))
    finally:
        _current.reset(token)


@contextmanager
def span(name: str, **attrs: Any) -> Iterator[Span]:
    trace = _current.get()
    begun = time.perf_counter()
    record = Span(name, (begun - trace.started) * 1000 if trace else 0.0, attrs=dict(attrs))
    with _tracer.start_as_current_span(f"rag.{name}") as exported:
        try:
            yield record
        finally:
            seconds = time.perf_counter() - begun
            record.duration_ms = seconds * 1000
            metrics.STAGE.labels(name).observe(seconds)
            for key, value in record.attrs.items():
                exported.set_attribute(f"rag.{key}", str(value))
            if trace:
                trace.spans.append(record)
