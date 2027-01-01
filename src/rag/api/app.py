"""HTTP layer: auth, rate limits, streaming, health, metrics and the learning labs."""

from __future__ import annotations

import hmac
import json
import logging
import time
import warnings
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field, model_validator

from rag.config import ChunkStrategy, Settings, load_settings
from rag.container import Container, build
from rag.ingestion.chunking import chunk_document
from rag.ingestion.loader import load_corpus
from rag.observability import metrics
from rag.observability.setup import setup_observability
from rag.pipeline import source_view
from rag.providers.base import ProviderError
from rag.types import Document

log = logging.getLogger("rag")
STATIC = Path(__file__).parent / "static"
CSP = (
    "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; "
    "img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=8000)
    session_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    stream: bool = True


class FeedbackRequest(BaseModel):
    request_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    rating: Literal["up", "down"]


class ChunkRequest(BaseModel):
    doc_id: str
    strategy: ChunkStrategy
    max_tokens: int = Field(default=220, ge=20, le=1000)
    overlap_tokens: int = Field(default=30, ge=0, le=500)

    @model_validator(mode="after")
    def _overlap_fits(self) -> ChunkRequest:
        if self.overlap_tokens >= self.max_tokens:
            raise ValueError("overlap_tokens must be smaller than max_tokens")
        return self


class SimilarityRequest(BaseModel):
    texts: list[Annotated[str, Field(min_length=1, max_length=1000)]] = Field(
        min_length=2, max_length=8
    )


class RetrieveRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def container(request: Request) -> Container:
    return request.app.state.container


C = Annotated[Container, Depends(container)]


def _bearer(header: str | None) -> str:
    scheme, _, token = (header or "").partition(" ")
    return token.strip() if scheme.lower() == "bearer" else ""


async def authorize(
    request: Request, c: C, authorization: Annotated[str | None, Header()] = None
) -> None:
    """Check the key, if keys are configured, then count the call against its rate limit."""
    keys = [k.get_secret_value() for k in c.settings.api_keys]
    token = _bearer(authorization)
    if keys and not any(hmac.compare_digest(token.encode(), k.encode()) for k in keys):
        raise HTTPException(401, "Missing or wrong API key")
    caller = token if keys else (request.client.host if request.client else "unknown")
    window = int(time.time() // 60)
    name = f"rate:{sha256(caller.encode()).hexdigest()[:16]}:{window}"
    if await c.kv.increment(name, 60) > c.settings.api.rate_limit_per_minute:
        raise HTTPException(
            429, "Too many requests", headers={"Retry-After": str(60 - int(time.time() % 60))}
        )


async def admin(c: C, authorization: Annotated[str | None, Header()] = None) -> None:
    key = c.settings.admin_key.get_secret_value()
    if not key and c.settings.env == "production":
        raise HTTPException(403, "Set RAG_ADMIN_KEY to use this endpoint")
    if key and not hmac.compare_digest(_bearer(authorization).encode(), key.encode()):
        raise HTTPException(401, "Missing or wrong admin key")


async def labs(c: C) -> None:
    if not c.settings.api.labs_enabled:
        raise HTTPException(404, "The labs are turned off")


api = APIRouter(prefix="/v1")
lab = APIRouter(prefix="/v1/lab", dependencies=[Depends(labs), Depends(authorize)])


@api.post("/chat", dependencies=[Depends(authorize)])
async def chat(body: ChatRequest, c: C) -> Response:
    if not body.stream:
        result = await c.pipeline.run(body.question, body.session_id)
        return JSONResponse(
            {
                "answer": result.answer,
                "outcome": result.outcome,
                "sources": result.sources,
                "trace": result.trace,
            }
        )

    async def events() -> AsyncIterator[str]:
        async for event in c.pipeline.stream(body.question, body.session_id):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@api.post("/feedback", status_code=204, dependencies=[Depends(authorize)])
async def feedback(body: FeedbackRequest) -> None:
    """The request id ties a thumb to its trace. Bad ones are the next golden-set cases."""
    metrics.FEEDBACK.labels(body.rating).inc()
    log.info("feedback", extra=body.model_dump())


@api.get("/info")
async def info(c: C) -> dict:
    s = c.settings
    return {
        "offline": s.offline,
        "labs": s.api.labs_enabled,
        "auth": bool(s.api_keys),
        "models": {
            "fast": s.models.fast.name,
            "strong": s.models.strong.name,
            "embedding": s.models.embedding,
            "dimensions": s.models.embedding_dimensions,
        },
        "release_mode": s.guardrails.release_mode,
        "semantic_threshold": s.cache.semantic_threshold,
        "chunking": s.chunking.model_dump(),
    }


@api.post("/admin/ingest", dependencies=[Depends(admin)])
async def ingest(c: C) -> dict:
    return (await c.ingest()).as_dict()


@lab.get("/documents")
async def documents(c: C) -> list[dict]:
    docs = load_corpus(c.settings.path(c.settings.corpus.path))
    return [{"doc_id": d.doc_id, "title": d.title} for d in docs]


@lab.post("/chunk")
async def lab_chunk(body: ChunkRequest, c: C) -> dict:
    docs = load_corpus(c.settings.path(c.settings.corpus.path))
    doc: Document | None = next((d for d in docs if d.doc_id == body.doc_id), None)
    if doc is None:
        raise HTTPException(404, "No such document")
    cfg = c.settings.chunking.model_copy(update=body.model_dump(exclude={"doc_id"}))
    chunks = await chunk_document(doc, cfg, c.count_tokens, c.embeddings.embed_documents)
    return {"chunks": [asdict(chunk) for chunk in chunks]}


@lab.post("/similarity")
async def lab_similarity(body: SimilarityRequest, c: C) -> dict:
    vectors = np.array(await c.embeddings.embed_documents(body.texts))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return {
        "matrix": np.round(vectors @ vectors.T, 4).tolist(),
        "preview": np.round(vectors[:, :48], 4).tolist(),
        "dimensions": vectors.shape[1],
    }


@lab.post("/retrieve")
async def lab_retrieve(body: RetrieveRequest, c: C) -> dict:
    vector = await c.embeddings.embed_query(body.question)
    cfg = c.settings.retrieval.model_copy(update={"mode": "hybrid", "rerank_skip_margin": 9.0})
    found = await c.retriever.search(body.question, vector, cfg)
    return {
        "hits": [source_view(i, h) for i, h in enumerate(found.candidates, 1)],
        "top_dense": found.top_dense,
        "min_dense_score": cfg.min_dense_score,
        "enough_evidence": found.enough_evidence,
        "final_k": cfg.final_k,
    }


def create_app(settings: Settings | None = None, built: Container | None = None) -> FastAPI:
    warnings.filterwarnings("ignore", message="Payload indexes have no effect")
    settings = settings or (built.settings if built else load_settings())
    setup_observability(settings.observability)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        c = built or build(settings)
        app.state.container = c
        report = await c.ingest()
        log.info("ready", extra={"provider": settings.provider, **report.as_dict()})
        yield
        await c.close()

    docs = None if settings.env == "production" else "/docs"
    app = FastAPI(title="RAG chatbot", lifespan=lifespan, docs_url=docs, redoc_url=None)
    if settings.api.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.api.cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Authorization", "Content-Type"],
        )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path != "/docs":  # its page loads scripts from a CDN
            response.headers["Content-Security-Policy"] = CSP
        return response

    @app.exception_handler(ProviderError)
    async def provider_down(_: Request, exc: ProviderError) -> JSONResponse:
        log.error("provider error", extra={"error": str(exc)})
        return JSONResponse({"detail": "The model is unavailable. Try again."}, 503)

    @app.get("/healthz")
    async def healthz() -> dict:
        """Is the process alive? Checks nothing else, so an outage elsewhere can't restart us."""
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(c: C) -> JSONResponse:
        """Can it serve traffic? Needs a reachable vector store with chunks in it."""
        try:
            chunks = await c.store.count()
        except Exception:
            return JSONResponse({"status": "vector store unreachable"}, 503)
        ready = chunks > 0
        status = "ready" if ready else "empty index"
        return JSONResponse({"status": status, "chunks": chunks}, 200 if ready else 503)

    @app.get("/metrics")
    async def prometheus() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/static/{name}")
    async def static(name: Literal["app.js", "style.css"]) -> FileResponse:
        return FileResponse(STATIC / name)

    app.include_router(api)
    app.include_router(lab)
    return app
