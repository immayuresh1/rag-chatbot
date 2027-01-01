"""Typed configuration: YAML layers, then environment variables, validated once at startup.

Unknown keys are errors, so a typo in a config file fails the boot and not a request.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

ROOT = Path(os.environ.get("RAG_ROOT", Path(__file__).resolve().parents[2]))


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Corpus(Section):
    path: str


class ModelTier(Section):
    name: str
    effort: Literal["none", "low", "medium", "high", "xhigh", "max"] = "none"
    max_output_tokens: int = Field(gt=0)


class Models(Section):
    embedding: str
    embedding_dimensions: int = Field(gt=0)
    moderation: str
    fast: ModelTier
    strong: ModelTier
    utility: ModelTier
    request_timeout_s: float
    max_retries: int
    prompt_cache_mode: Literal["explicit", "implicit"]


class Price(Section):
    input: float
    cached_input: float = 0.0
    cache_write: float = 0.0
    output: float = 0.0


ChunkStrategy = Literal["fixed", "recursive", "markdown", "semantic"]


class Chunking(Section):
    strategy: ChunkStrategy
    max_tokens: int = Field(ge=20)
    overlap_tokens: int = Field(ge=0)
    semantic_percentile: float = Field(ge=0, le=100)
    contextual_header: bool

    @model_validator(mode="after")
    def _overlap_fits(self) -> Chunking:
        if self.overlap_tokens >= self.max_tokens:
            raise ValueError("overlap_tokens must be smaller than max_tokens")
        return self


class VectorStoreConfig(Section):
    url: str


class Retrieval(Section):
    mode: Literal["dense", "sparse", "hybrid"]
    candidates: int = Field(gt=0)
    rrf_k: int = Field(gt=0)
    final_k: int = Field(gt=0)
    min_dense_score: float
    rerank: bool
    rerank_candidates: int = Field(gt=0)
    rerank_skip_margin: float


class CacheConfig(Section):
    enabled: bool
    redis_url: str
    embedding_ttl_s: int
    answer_ttl_s: int
    semantic_enabled: bool
    semantic_threshold: float = Field(ge=0, le=1)
    contrast_terms: list[list[str]] = []


class Routing(Section):
    strong_threshold: float
    weak_retrieval_score: float
    escalate_on_ungrounded: bool
    breaker_failures: int
    breaker_cooldown_s: float


class Guardrails(Section):
    max_question_chars: int
    injection_threshold: float
    redact_pii: bool
    moderation: bool
    moderation_fail_open: bool
    groundedness: bool
    min_groundedness: float
    release_mode: Literal["stream_then_verify", "verify_then_release"]


class Conversation(Section):
    ttl_s: int
    max_turns: int


class Observability(Section):
    service_name: str
    otlp_endpoint: str
    log_level: str
    log_content: bool


class Api(Section):
    rate_limit_per_minute: int
    labs_enabled: bool
    cors_origins: list[str]


class EvaluationConfig(Section):
    golden_path: str
    cache_pairs_path: str
    gates: dict[str, float]


class Settings(Section):
    provider: Literal["auto", "openai", "offline"]
    corpus: Corpus
    models: Models
    pricing: dict[str, Price]
    chunking: Chunking
    vector_store: VectorStoreConfig
    retrieval: Retrieval
    cache: CacheConfig
    routing: Routing
    guardrails: Guardrails
    conversation: Conversation
    observability: Observability
    api: Api
    evaluation: EvaluationConfig

    # From the environment only.
    env: Literal["development", "production"] = "development"
    openai_api_key: SecretStr = SecretStr("")
    api_keys: list[SecretStr] = []
    admin_key: SecretStr = SecretStr("")

    @model_validator(mode="after")
    def _production_is_safe(self) -> Settings:
        if self.provider == "openai" and not self.openai_api_key.get_secret_value():
            raise ValueError("provider is 'openai' but OPENAI_API_KEY is not set")
        if self.env == "production" and not self.api_keys:
            raise ValueError("RAG_API_KEYS must be set when RAG_ENV=production")
        return self

    @property
    def offline(self) -> bool:
        return self.provider == "offline"

    def path(self, relative: str) -> Path:
        return ROOT / relative

    def answer_fingerprint(self) -> str:
        """Identifies every setting that can change an answer. Part of the cache key."""
        parts = [
            self.models.model_dump_json(),
            self.retrieval.model_dump_json(),
            self.chunking.model_dump_json(),
            self.guardrails.model_dump_json(),
            self.routing.model_dump_json(),
        ]
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def _merge(base: dict[str, Any], top: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in top.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _read(name: str) -> dict[str, Any]:
    return yaml.safe_load((ROOT / "config" / f"{name}.yaml").read_text("utf-8")) or {}


def _env_overrides(environ: dict[str, str]) -> dict[str, Any]:
    """RAG__RETRIEVAL__FINAL_K=6 becomes {"retrieval": {"final_k": 6}}."""
    out: dict[str, Any] = {}
    for key, raw in environ.items():
        if not key.startswith("RAG__"):
            continue
        *parents, leaf = key[5:].lower().split("__")
        node = out
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = yaml.safe_load(raw) if raw else ""
    return out


def load_settings(environ: dict[str, str] | None = None) -> Settings:
    if environ is None:
        load_dotenv(ROOT / ".env")
        environ = dict(os.environ)
    env = environ.get("RAG_ENV") or "development"
    if env not in ("development", "production"):
        raise ValueError(f"RAG_ENV must be development or production, not {env!r}")
    key = environ.get("OPENAI_API_KEY", "").strip()
    overrides = _env_overrides(environ)

    data = _merge(_read("base"), _read(env))
    provider = overrides.get("provider", data["provider"])
    if provider == "auto":
        provider = "openai" if key else "offline"
    if provider == "offline":
        data = _merge(data, _read("offline"))
    data = _merge(data, overrides)
    data |= {
        "provider": provider,
        "env": env,
        "openai_api_key": key,
        "api_keys": [k.strip() for k in environ.get("RAG_API_KEYS", "").split(",") if k.strip()],
        "admin_key": environ.get("RAG_ADMIN_KEY", "").strip(),
    }
    return Settings.model_validate(data)
