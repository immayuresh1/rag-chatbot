"""Prometheus metrics, served at /metrics."""

from prometheus_client import Counter, Histogram

REQUESTS = Counter("rag_requests_total", "Questions, by how they ended", ["outcome"])
LATENCY = Histogram(
    "rag_request_seconds",
    "Time to the complete, checked answer",
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 13, 30),
)
FIRST_TOKEN = Histogram(
    "rag_first_token_seconds",
    "Time to the first visible word",
    buckets=(0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10),
)
STAGE = Histogram(
    "rag_stage_seconds",
    "Time spent in one stage",
    ["stage"],
    buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10),
)
TOKENS = Counter("rag_tokens_total", "Tokens used", ["model", "kind"])
COST = Counter("rag_cost_usd_total", "Estimated spend in US dollars", ["model"])
CACHE = Counter("rag_cache_total", "Answer cache lookups", ["result"])
GUARDRAIL = Counter("rag_guardrail_total", "Guardrail results", ["name", "result"])
ROUTE = Counter("rag_route_total", "Model tier chosen", ["tier", "reason"])
GROUNDEDNESS = Histogram(
    "rag_groundedness", "Share of claims that the sources support", buckets=(0.2, 0.4, 0.6, 0.8, 1)
)
FEEDBACK = Counter("rag_feedback_total", "Thumbs from users", ["rating"])
