"""The real OpenAI SDK against a fake server, to check what we send and how we read replies."""

import json
import re

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic import BaseModel

from rag import container
from rag.config import load_settings
from rag.providers.base import ProviderError
from rag.providers.offline import OfflineProvider
from rag.providers.openai_provider import OpenAIProvider
from rag.text import approx_tokens
from rag.types import Usage

MODELS = load_settings({"OPENAI_API_KEY": "x"}).models
USAGE = {
    "input_tokens": 100,
    "input_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 10},
    "output_tokens": 7,
    "output_tokens_details": {"reasoning_tokens": 0},
    "total_tokens": 107,
}


def response(text="", status="completed"):
    content = [{"type": "output_text", "text": text, "annotations": []}]
    message = {
        "id": "m", "type": "message", "role": "assistant", "status": status, "content": content,
    }  # fmt: skip
    return {
        "id": "r", "object": "response", "created_at": 0, "model": "m", "status": status,
        "output": [message], "usage": USAGE, "parallel_tool_calls": False, "tools": [],
        "tool_choice": "auto", "error": None, "incomplete_details": None, "instructions": None,
        "metadata": {}, "temperature": None, "top_p": None,
    }  # fmt: skip


def provider(handler):
    seen = []

    def handle(request):
        seen.append((request.url.path, json.loads(request.content)))
        return handler(request)

    http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    return OpenAIProvider(AsyncOpenAI(api_key="x", http_client=http, max_retries=0), MODELS), seen


def sse(*events):
    body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})


def delta(text):
    return {
        "type": "response.output_text.delta", "delta": text, "item_id": "m", "output_index": 0,
        "content_index": 0, "sequence_number": 1, "logprobs": [],
    }  # fmt: skip


async def test_stream_sends_the_right_request_and_reads_usage():
    done = {"type": "response.completed", "response": response("Hi there"), "sequence_number": 3}
    p, seen = provider(lambda _: sse(delta("Hi "), delta("there"), done))
    out = [x async for x in p.stream(MODELS.fast, "SYS", "USER")]
    assert out == ["Hi ", "there", Usage("gpt-6-luna", 100, 40, 10, 7)]
    path, body = seen[0]
    assert path == "/v1/responses"
    assert body["model"] == "gpt-6-luna" and body["reasoning"] == {"effort": "none"}
    assert body["instructions"] == "SYS" and body["input"] == "USER"
    assert body["store"] is False and body["prompt_cache_options"] == {"mode": "explicit"}


async def test_a_stream_that_ends_early_is_a_failure():
    p, _ = provider(lambda _: sse(delta("Hi ")))
    with pytest.raises(ProviderError, match="early"):
        [x async for x in p.stream(MODELS.fast, "", "u")]


async def test_http_errors_become_provider_errors():
    p, _ = provider(lambda _: httpx.Response(429, json={"error": {"message": "slow down"}}))
    with pytest.raises(ProviderError, match="RateLimitError"):
        [x async for x in p.stream(MODELS.fast, "", "u")]
    with pytest.raises(ProviderError):
        await p.embed(["a"])
    with pytest.raises(ProviderError):
        await p.flagged("a")


async def test_structured_output():
    class Shape(BaseModel):
        n: int

    p, seen = provider(lambda _: httpx.Response(200, json=response('{"n": 4}')))
    parsed, usage = await p.parse(MODELS.utility, "s", "u", Shape)
    assert parsed.n == 4 and usage.output_tokens == 7
    assert seen[0][1]["text"]["format"]["type"] == "json_schema"
    p, _ = provider(lambda _: httpx.Response(200, json=response('{"n": ', "incomplete")))
    with pytest.raises(ProviderError):
        await p.parse(MODELS.utility, "s", "u", Shape)


async def test_embeddings_are_batched_and_keep_their_order():
    def handler(request):
        texts = json.loads(request.content)["input"]
        rows = [
            {"object": "embedding", "index": i, "embedding": [float(t)]}
            for i, t in enumerate(texts)
        ]
        usage = {"prompt_tokens": len(texts), "total_tokens": len(texts)}
        data = {"object": "list", "data": rows[::-1], "model": "m", "usage": usage}
        return httpx.Response(200, json=data)

    p, seen = provider(handler)
    vectors, usage = await p.embed([str(i) for i in range(300)])
    assert [v[0] for v in vectors] == list(range(300))
    assert len(seen) == 3 and usage.input_tokens == 300
    assert seen[0][1]["dimensions"] == 1536


async def test_whole_pipeline_over_the_sdk(monkeypatch):
    """Every OpenAI call of one question: embed, moderate, rerank, write, judge."""
    monkeypatch.setattr(container, "token_counter", lambda offline: approx_tokens)
    vectors = OfflineProvider(1536, "")
    answer = "Team costs $89 per month [1]."

    def handler(request):
        body = json.loads(request.content)
        if request.url.path.endswith("/embeddings"):
            rows = [
                {"object": "embedding", "index": i, "embedding": vectors._vector(text)}
                for i, text in enumerate(body["input"])
            ]
            usage = {"prompt_tokens": 5, "total_tokens": 5}
            data = {"object": "list", "data": rows, "model": "m", "usage": usage}
            return httpx.Response(200, json=data)
        if request.url.path.endswith("/moderations"):
            result = {"flagged": False, "categories": {}, "category_scores": {}}
            return httpx.Response(200, json={"id": "x", "model": "m", "results": [result]})
        if body.get("stream"):
            done = {"type": "response.completed", "response": response(answer)}
            return sse(delta(answer), done | {"sequence_number": 2})
        if body["text"]["format"]["name"] == "PassageScores":
            found = re.findall(r'<passage id="(\d+)">\n(.*?)\n</passage>', body["input"], re.S)
            scores = [{"id": int(i), "score": 10 if "costs $89" in t else 1} for i, t in found]
            return httpx.Response(200, json=response(json.dumps({"scores": scores})))
        claims = [{"claim": "Team costs $89", "supported": True}]
        return httpx.Response(200, json=response(json.dumps({"claims": claims})))

    p, seen = provider(handler)
    settings = load_settings({"OPENAI_API_KEY": "x", "RAG__RETRIEVAL__RERANK_SKIP_MARGIN": "9"})
    c = container.build(settings, p)
    await c.ingest()
    result = await c.pipeline.run("How much does the Team plan cost per month?")
    assert (result.outcome, result.answer) == ("answered", answer)
    assert "costs $89" in result.sources[0]["text"]
    assert result.trace["cost_usd"] > 0
    assert {"/v1/embeddings", "/v1/moderations", "/v1/responses"} == {path for path, _ in seen}
    await c.close()
