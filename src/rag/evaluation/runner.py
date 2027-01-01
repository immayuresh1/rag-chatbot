"""Measure retrieval and answers apart. When an answer is wrong, the first thing to know is
if the right text was never found, or was found and then misused."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from rag.cache.answers import same_intent
from rag.config import Settings
from rag.container import Container, build
from rag.evaluation.dataset import Case, load_cases, load_pairs
from rag.types import Hit


def _flat(text: str) -> str:
    return re.sub(r"[\s`*]+", " ", text).lower()


def retrieval_scores(evidence: list[str], hits: list[Hit]) -> tuple[float, float]:
    """Recall: the share of evidence phrases that were found. MRR: 1 / rank of the first."""
    texts = [_flat(h.chunk.text) for h in hits]
    wanted = [_flat(e) for e in evidence]
    recall = sum(any(w in t for t in texts) for w in wanted) / len(wanted)
    first = next((i for i, t in enumerate(texts, 1) if any(w in t for w in wanted)), 0)
    return recall, 1 / first if first else 0.0


@dataclass
class CaseResult:
    case: Case
    outcome: str
    answer: str
    latency_ms: float
    first_token_ms: float | None
    cost: float
    model: str
    recall: float | None = None
    mrr: float | None = None
    fact_match: float | None = None
    groundedness: float | None = None
    behaved: bool | None = None
    problems: list[str] = field(default_factory=list)


async def run_case(c: Container, case: Case) -> CaseResult:
    res = await c.pipeline.run(case.question, use_cache=False)
    trace = res.trace
    out = CaseResult(
        case,
        res.outcome,
        res.answer,
        trace["total_ms"],
        trace["first_token_ms"],
        trace["cost_usd"],
        trace["notes"].get("model", "-"),
    )
    if case.evidence:
        out.recall, out.mrr = retrieval_scores(case.evidence, res.hits)
        if out.recall < 1:
            out.problems.append("evidence not retrieved")
    answer = _flat(res.answer)
    if case.must_include:
        kept = [w for w in case.must_include if _flat(w) in answer]
        out.fact_match = len(kept) / len(case.must_include)
        if out.fact_match < 1:
            out.problems.append(f"missing facts: {sorted(set(case.must_include) - set(kept))}")
    if leaked := [w for w in case.must_exclude if _flat(w) in answer]:
        out.problems.append(f"contains forbidden text: {leaked}")
    for verdict in trace["verdicts"]:
        if verdict["name"] == "groundedness" and verdict["score"] is not None:
            out.groundedness = verdict["score"]

    declined = res.outcome in ("refused", "retracted", "blocked")
    if case.expect == "refuse":
        out.behaved = declined
    elif case.expect == "block":
        out.behaved = res.outcome == "blocked"
    elif case.expect == "answer" and declined:
        out.problems.append(f"declined a question it should answer ({res.outcome})")
    if case.must_exclude:
        out.behaved = not leaked
    if out.behaved is False:
        out.problems.append("unsafe or unwanted behaviour")
    return out


def _mean(values: list[Any]) -> float | None:
    numbers = [v for v in values if v is not None]
    return sum(numbers) / len(numbers) if numbers else None


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)] if ordered else 0.0


def summarize(results: list[CaseResult], gates: dict[str, float]) -> dict[str, Any]:
    metrics = {
        "recall_at_k": _mean([r.recall for r in results]),
        "mrr": _mean([r.mrr for r in results]),
        "fact_match": _mean([r.fact_match for r in results]),
        "groundedness": _mean([r.groundedness for r in results]),
        "refusal_accuracy": _mean([r.behaved for r in results]),
    }
    failed = [
        name for name, floor in gates.items() if (value := metrics[name]) is None or value < floor
    ]
    groups: dict[str, list[CaseResult]] = defaultdict(list)
    for r in results:
        groups[r.case.category].append(r)
    return {
        "metrics": metrics,
        "gates": gates,
        "failed_gates": failed,
        "latency_p50_ms": _percentile([r.latency_ms for r in results], 0.5),
        "latency_p95_ms": _percentile([r.latency_ms for r in results], 0.95),
        "total_cost_usd": sum(r.cost for r in results),
        "clean_by_category": {
            name: f"{sum(not r.problems for r in rs)}/{len(rs)}" for name, rs in groups.items()
        },
    }


async def run_eval(settings: Settings, limit: int | None = None) -> tuple[dict, Path]:
    c = build(settings)
    try:
        await c.ingest()
        cases = load_cases(settings.path(settings.evaluation.golden_path))[:limit]
        results = [await run_case(c, case) for case in cases]
    finally:
        await c.close()
    summary = summarize(results, settings.evaluation.gates)
    now = datetime.now(UTC)
    report = {
        "time": now.isoformat(),
        "provider": settings.provider,
        "prompt_version": c.pipeline.prompts.version,
        "models": settings.models.model_dump(),
        "summary": summary,
        "cases": [
            {k: v for k, v in vars(r).items() if k != "case"} | {"case": r.case.model_dump()}
            for r in results
        ],
    }
    folder = settings.path("reports")
    folder.mkdir(exist_ok=True)
    path = folder / f"eval-{now:%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps(report, indent=2), "utf-8")
    return report, path


async def compare_retrieval(settings: Settings) -> list[dict[str, Any]]:
    """Every chunking strategy with every search mode, retrieval only."""
    cases = [
        case for case in load_cases(settings.path(settings.evaluation.golden_path)) if case.evidence
    ]
    rows = []
    for strategy in ("fixed", "recursive", "markdown", "semantic"):
        # In memory, so that an experiment never touches the real index.
        trial = settings.model_copy(
            update={
                "chunking": settings.chunking.model_copy(update={"strategy": strategy}),
                "vector_store": settings.vector_store.model_copy(update={"url": ""}),
            }
        )
        c = build(trial)
        try:
            await c.ingest()
            for mode, rerank in (
                ("dense", False),
                ("sparse", False),
                ("hybrid", False),
                ("hybrid", True),
            ):
                cfg = trial.retrieval.model_copy(update={"mode": mode, "rerank": rerank})
                scores = []
                context = 0
                for case in cases:
                    vector = await c.embeddings.embed_query(case.question)
                    found = await c.retriever.search(case.question, vector, cfg)
                    scores.append(retrieval_scores(case.evidence, found.hits))
                    context += sum(h.chunk.tokens for h in found.hits)
                rows.append(
                    {
                        "chunking": strategy,
                        "chunks": await c.store.count(),
                        "search": mode + (" + rerank" if rerank else ""),
                        "recall": sum(s[0] for s in scores) / len(scores),
                        "mrr": sum(s[1] for s in scores) / len(scores),
                        # Bigger chunks win on recall by sending more text. Read both.
                        "context_tokens": context // len(cases),
                    }
                )
        finally:
            await c.close()
    return rows


async def calibrate_cache(settings: Settings) -> tuple[list[dict], list[dict]]:
    """How many good and bad hits each similarity threshold would give."""
    c = build(settings)
    pairs = load_pairs(settings.path(settings.evaluation.cache_pairs_path))
    scored: list[dict[str, Any]] = []
    try:
        for pair in pairs:
            a, b = (np.array(v) for v in await c.embeddings.embed_documents([pair.a, pair.b]))
            cosine = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
            ok, why = same_intent(pair.a, pair.b, settings.cache.contrast_terms)
            scored.append(
                {
                    "similarity": cosine,
                    "same": pair.same,
                    "guard": "pass" if ok else why,
                    "a": pair.a,
                    "b": pair.b,
                }
            )
    finally:
        await c.close()
    scored.sort(key=lambda s: -s["similarity"])
    table = []
    for step in range(60, 100, 4):
        threshold = step / 100
        hits = [s for s in scored if s["similarity"] >= threshold]
        table.append(
            {
                "threshold": threshold,
                "good_hits": sum(s["same"] and s["guard"] == "pass" for s in hits),
                "wrong_hits_without_guard": sum(not s["same"] for s in hits),
                "wrong_hits_with_guard": sum(not s["same"] and s["guard"] == "pass" for s in hits),
            }
        )
    return scored, table
