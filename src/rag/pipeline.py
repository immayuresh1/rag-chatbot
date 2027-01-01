"""The whole request path, top to bottom. Read this file first.

question
  1. input guardrails     length, injection patterns, PII masking      (local, free)
  2. moderation           runs at the same time as steps 3 to 5
  3. rewrite              only for follow-up questions
  4. answer cache         exact, then semantic
  5. retrieve             dense + sparse -> fusion -> rerank
  6. evidence gate        nothing relevant? say so, without calling the LLM
  7. route                small or strong model, by difficulty
  8. generate             streamed; the other model takes over on failure
  9. output guardrails    leaks, citations, groundedness; may escalate or retract
 10. remember             cache the answer, save the turn
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from rag.cache.answers import AnswerCache
from rag.config import Settings
from rag.embeddings.service import EmbeddingService
from rag.generation.conversation import ConversationStore, Rewriter
from rag.generation.prompts import Prompts
from rag.guardrails.input import check_injection, check_length, drop_poisoned
from rag.guardrails.output import GroundednessJudge, StreamScrubber, check_citations
from rag.guardrails.pii import redact
from rag.observability import metrics
from rag.observability.trace import Trace, span, use_trace
from rag.providers.base import LLM, Moderator, ProviderError
from rag.retrieval.retriever import Retriever
from rag.retrieval.store import ChunkStore
from rag.routing.router import Router, Tier
from rag.types import Hit, Turn, Usage, Verdict

log = logging.getLogger("rag")
Event = dict[str, Any]
Emit = Callable[[Event], Awaitable[None]]

BLOCKED = "I can't help with that request. Try asking about Tessera's plans, backups or security."
UNAVAILABLE = "The model is unavailable. Try again."
TOO_LONG = "That question is empty or too long. Please send a shorter one."


@dataclass
class Result:
    answer: str
    outcome: str  # answered | cached | refused | blocked | retracted
    sources: list[dict[str, Any]] = field(default_factory=list)
    trace: dict[str, Any] = field(default_factory=dict)
    hits: list[Hit] = field(default_factory=list)


@dataclass
class Checked:
    """A generated answer after the output guardrails."""

    answer: str
    passed: bool
    refused: bool
    cacheable: bool


def source_view(number: int, hit: Hit) -> dict[str, Any]:
    return {
        "number": number,
        "doc_id": hit.chunk.doc_id,
        "title": hit.chunk.title,
        "section": hit.chunk.section.split(" > ")[-1],
        "text": hit.chunk.text,
        "dense_score": hit.dense_score,
        "dense_rank": hit.dense_rank,
        "sparse_score": hit.sparse_score,
        "sparse_rank": hit.sparse_rank,
        "fused_score": hit.fused_score,
        "rerank_score": hit.rerank_score,
    }


async def _silent(_: Event) -> None:
    return None


class Pipeline:
    def __init__(
        self,
        *,
        settings: Settings,
        prompts: Prompts,
        llm: LLM,
        moderator: Moderator,
        embeddings: EmbeddingService,
        store: ChunkStore,
        retriever: Retriever,
        cache: AnswerCache,
        router: Router,
        judge: GroundednessJudge,
        rewriter: Rewriter,
        conversations: ConversationStore,
    ):
        self.settings = settings
        self.prompts = prompts
        self.llm = llm
        self.moderator = moderator
        self.embeddings = embeddings
        self.store = store
        self.retriever = retriever
        self.cache = cache
        self.router = router
        self.judge = judge
        self.rewriter = rewriter
        self.conversations = conversations

    # ---- entry points -------------------------------------------------------------

    async def stream(self, question: str, session_id: str | None = None) -> AsyncIterator[Event]:
        """Run the request in its own task and yield its events. If the caller goes away,
        the task is cancelled, so nobody pays for an answer that nobody reads."""
        queue: asyncio.Queue[Event | None] = asyncio.Queue()

        async def work() -> None:
            try:
                await self.run(question, session_id, queue.put)
            except ProviderError as exc:
                log.error("request failed", extra={"error": str(exc)})
                await queue.put({"type": "error", "message": UNAVAILABLE})
            except Exception:
                log.exception("request crashed")
                await queue.put({"type": "error", "message": "Something went wrong on our side."})
            finally:
                await queue.put(None)

        task = asyncio.create_task(work())
        try:
            while (event := await queue.get()) is not None:
                yield event
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def run(
        self,
        question: str,
        session_id: str | None = None,
        emit: Emit = _silent,
        use_cache: bool = True,
    ) -> Result:
        session_id = session_id or uuid.uuid4().hex
        trace = Trace(self.settings.pricing, self.settings.observability.log_content)
        await emit({"type": "start", "request_id": trace.request_id, "session_id": session_id})
        outcome = "error"
        try:
            with use_trace(trace):
                result = await self._run(question.strip(), session_id, emit, trace, use_cache)
            outcome = result.outcome
        finally:
            seconds = trace.elapsed_ms() / 1000
            metrics.REQUESTS.labels(outcome).inc()
            metrics.LATENCY.observe(seconds)
            extra = {
                "request_id": trace.request_id,
                "outcome": outcome,
                "latency_ms": round(seconds * 1000),
                "first_token_ms": trace.first_token_ms and round(trace.first_token_ms),
                "cost_usd": round(trace.cost, 6),
                **trace.safe_notes(),
            }
            log.info("request", extra=extra)
        result.trace = trace.as_dict()
        await emit(
            {
                "type": "final",
                "answer": result.answer,
                "outcome": result.outcome,
                "sources": result.sources,
                "trace": result.trace,
            }
        )
        return result

    # ---- the steps ----------------------------------------------------------------

    async def _run(
        self, question: str, session_id: str, emit: Emit, trace: Trace, use_cache: bool
    ) -> Result:
        guard = self.settings.guardrails

        # 1. Cheap local checks come first: a blocked request should cost nothing.
        with span("input_guardrails"):
            if not trace.verdict(check_length(question, guard.max_question_chars)).passed:
                return Result(TOO_LONG, "blocked")
            if not trace.verdict(check_injection(question, guard.injection_threshold)).passed:
                return Result(BLOCKED, "blocked")
            found: list[str] = []
            if guard.redact_pii:
                question, found = redact(question)
                trace.verdict(Verdict("pii_input", not found, ", ".join(found) or "none found"))

        # 2. Moderation needs a network call, so it runs beside retrieval and not before it.
        moderation = asyncio.create_task(self._moderate(question, trace))
        try:
            # 3. Make a follow-up stand alone.
            history = await self.conversations.load(session_id)
            standalone = question
            if self.rewriter.needed(question, history):
                with span("rewrite"):
                    standalone = await self.rewriter.rewrite(question, history)
            trace.note("standalone_question", standalone)

            # 4. Answer cache. Questions with personal data stay out of this shared cache.
            use_cache = use_cache and self.settings.cache.enabled and not found
            scope = await self._cache_scope()
            entry = None
            if use_cache:
                with span("cache_exact"):
                    entry = await self.cache.get_exact(scope, standalone)
                if entry:
                    trace.note("cache", "exact hit")
            vector: list[float] = []
            if not entry:
                with span("embed_query"):
                    vector = await self.embeddings.embed_query(standalone)
                if use_cache and self.settings.cache.semantic_enabled:
                    with span("cache_semantic"):
                        entry, note = await self.cache.get_semantic(scope, standalone, vector)
                    trace.note("cache", "semantic hit" if entry else "miss")
                    trace.note("cache_note", note)
            if use_cache:
                metrics.CACHE.labels(trace.notes.get("cache", "miss").replace(" ", "_")).inc()
            if entry:
                if not await moderation:
                    return Result(BLOCKED, "blocked")
                trace.mark_first_token()
                turn = Turn(question, entry["answer"])
                await self.conversations.append(session_id, history, turn)
                return Result(entry["answer"], "cached", entry["sources"])

            # 5. Retrieve.
            await emit({"type": "status", "message": "Searching the documents"})
            with span("retrieve") as s:
                found_chunks = await self.retriever.search(standalone, vector)
                hits, verdict = drop_poisoned(found_chunks.hits, guard.injection_threshold)
                trace.verdict(verdict)
                s.set(top_dense=round(found_chunks.top_dense, 3), rerank=found_chunks.rerank_note)
            trace.note("rerank", found_chunks.rerank_note)

            if not await moderation:
                return Result(BLOCKED, "blocked")
        finally:
            if not moderation.done():
                moderation.cancel()

        sources = [source_view(i, h) for i, h in enumerate(hits, 1)]

        # 6. Evidence gate. With no relevant text, the model could only guess.
        enough = found_chunks.enough_evidence and bool(hits)
        trace.verdict(
            Verdict(
                "evidence",
                enough,
                f"best match {found_chunks.top_dense:.2f}, "
                f"needs {self.settings.retrieval.min_dense_score}",
                round(found_chunks.top_dense, 3),
            )
        )
        if not enough:
            return Result(self.prompts.refusal, "refused", [], hits=hits)

        # 7. Route.
        route = self.router.route(
            standalone, found_chunks.top_dense, len({h.chunk.doc_id for h in hits})
        )
        metrics.ROUTE.labels(route.tier, "scored").inc()
        trace.note("route", {"tier": route.tier, "score": route.score, "reasons": route.reasons})
        await emit({"type": "sources", "sources": sources})

        # 8 and 9. Generate and check. A failed check earns one retry on the strong model.
        checked, used = await self._generate(standalone, hits, route.tier, emit, trace)
        if not checked.passed and used == "fast" and self.settings.routing.escalate_on_ungrounded:
            metrics.ROUTE.labels("strong", "escalated").inc()
            trace.note("escalated", "the fast model's answer failed its checks")
            await emit({"type": "reset", "message": "Checking that again with a stronger model"})
            checked, used = await self._generate(standalone, hits, "strong", emit, trace)
        if not checked.passed:
            await emit({"type": "reset", "message": "That answer did not pass its checks"})
            return Result(self.prompts.refusal, "retracted", sources, hits=hits)

        # 10. Remember.
        if checked.refused:
            return Result(checked.answer, "refused", [], hits=hits)
        if use_cache and checked.cacheable:
            await self.cache.put(
                scope, standalone, vector, {"answer": checked.answer, "sources": sources}
            )
        await self.conversations.append(session_id, history, Turn(question, checked.answer))
        return Result(checked.answer, "answered", sources, hits=hits)

    async def _moderate(self, question: str, trace: Trace) -> bool:
        guard = self.settings.guardrails
        if not guard.moderation:
            return True
        with span("moderation"):
            try:
                categories = await self.moderator.flagged(question)
            except ProviderError as exc:
                log.warning("moderation unavailable", extra={"error": str(exc)})
                open_ = guard.moderation_fail_open
                detail = f"unavailable, {'allowed' if open_ else 'refused'} by configuration"
                return trace.verdict(Verdict("moderation", open_, detail)).passed
        detail = ", ".join(categories) or "clean"
        return trace.verdict(Verdict("moderation", not categories, detail)).passed

    async def _cache_scope(self) -> str:
        parts = (
            await self.store.version(),
            self.prompts.version,
            self.settings.answer_fingerprint(),
        )
        return ":".join(parts)

    async def _generate(
        self, question: str, hits: list[Hit], first: Tier, emit: Emit, trace: Trace
    ) -> tuple[Checked, Tier]:
        """Write an answer and check it. If a model fails, the other tier takes over."""
        live = self.settings.guardrails.release_mode == "stream_then_verify"
        system, user = self.prompts.system(), self.prompts.user(question, hits)
        allowed = "\n".join(h.chunk.text for h in hits)
        last_error: ProviderError | None = None

        for attempt, tier in enumerate(self.router.attempts(first)):
            model = self.router.tiers[tier]
            await emit({"type": "status", "message": f"Writing with {model.name}"})
            scrubber = StreamScrubber(self.prompts.canary, allowed)
            shown: list[str] = []
            try:
                with span("generate", model=model.name, tier=tier, attempt=attempt + 1):
                    async for piece in self.llm.stream(model, system, user):
                        if isinstance(piece, Usage):
                            trace.add_usage(piece)
                            continue
                        safe = scrubber.push(piece)
                        if safe:
                            shown.append(safe)
                            if live:
                                trace.mark_first_token()
                                await emit({"type": "token", "text": safe})
            except ProviderError as exc:
                last_error = exc
                self.router.breakers[tier].record(ok=False)
                metrics.ROUTE.labels(tier, "failed").inc()
                trace.note("fallback", f"{model.name} failed: {exc}")
                if live and shown:
                    await emit({"type": "reset", "message": "Switching to another model"})
                continue
            self.router.breakers[tier].record(ok=True)
            trace.note("model", model.name)
            rest = scrubber.flush()
            shown.append(rest)
            if live and rest:
                trace.mark_first_token()
                await emit({"type": "token", "text": rest})
            await emit({"type": "status", "message": "Checking the answer"})
            checked = await self._check("".join(shown).strip(), question, hits, scrubber, trace)
            if checked.passed:
                trace.mark_first_token()
            return checked, tier

        raise last_error or ProviderError("no model available")

    async def _check(
        self, answer: str, question: str, hits: list[Hit], scrubber: StreamScrubber, trace: Trace
    ) -> Checked:
        guard = self.settings.guardrails
        leaks = sorted(set(scrubber.found))
        trace.verdict(Verdict("output_leak", not leaks, ", ".join(leaks) or "nothing to mask"))
        if "CANARY" in leaks:
            return Checked(answer, passed=False, refused=False, cacheable=False)
        if self.prompts.is_refusal(answer):
            return Checked(self.prompts.refusal, passed=True, refused=True, cacheable=False)

        answer, cited = check_citations(answer, len(hits))
        if not trace.verdict(cited).passed:
            return Checked(answer, passed=False, refused=False, cacheable=False)
        if not guard.groundedness:
            return Checked(answer, passed=True, refused=False, cacheable=not leaks)

        with span("groundedness"):
            try:
                score, unsupported = await self.judge.judge(question, answer, hits)
            except ProviderError as exc:
                # No verdict. Words that are already on screen stay; held-back words don't go out.
                log.warning("groundedness check unavailable", extra={"error": str(exc)})
                ok = guard.release_mode == "stream_then_verify"
                trace.verdict(Verdict("groundedness", ok, "check unavailable"))
                return Checked(answer, passed=ok, refused=False, cacheable=False)
        metrics.GROUNDEDNESS.observe(score)
        ok = score >= guard.min_groundedness
        detail = f"{len(unsupported)} unsupported, needs {guard.min_groundedness}"
        if unsupported:
            trace.note("unsupported_claims", unsupported)
        trace.verdict(Verdict("groundedness", ok, detail, round(score, 2)))
        return Checked(answer, passed=ok, refused=False, cacheable=ok and not leaks)
