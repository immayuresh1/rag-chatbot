import json

import pytest
from fastapi.testclient import TestClient

from rag.api.app import create_app
from rag.config import load_settings

TEAM = {"question": "How much does the Team plan cost per month?"}


@pytest.fixture
def client():
    with TestClient(create_app(load_settings({}))) as c:
        yield c


def test_streaming_chat(client):
    res = client.post("/v1/chat", json=TEAM)
    events = [json.loads(line[6:]) for line in res.text.split("\n\n") if line]
    assert events[0]["type"] == "start" and events[-1]["type"] == "final"
    assert "89" in events[-1]["answer"]


def test_plain_chat_feedback_and_metrics(client):
    body = client.post("/v1/chat", json={**TEAM, "stream": False}).json()
    assert body["outcome"] == "answered"
    vote = {"request_id": body["trace"]["request_id"], "rating": "down"}
    assert client.post("/v1/feedback", json=vote).status_code == 204
    text = client.get("/metrics").text
    assert 'rag_feedback_total{rating="down"}' in text and "rag_first_token_seconds" in text


def test_health_page_and_labs(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").json()["chunks"] > 20
    page = client.get("/")
    assert (
        "Glass-box" in page.text and "script-src 'self'" in page.headers["content-security-policy"]
    )
    doc = client.get("/v1/lab/documents").json()[0]["doc_id"]
    chunks = client.post("/v1/lab/chunk", json={"doc_id": doc, "strategy": "semantic"})
    assert chunks.json()["chunks"]
    bad = {"doc_id": "../../.env", "strategy": "fixed"}
    assert client.post("/v1/lab/chunk", json=bad).status_code == 404
    matrix = client.post("/v1/lab/similarity", json={"texts": ["a b c", "a b c"]}).json()["matrix"]
    assert matrix[0][1] == pytest.approx(1)
    assert client.post("/v1/lab/retrieve", json={"question": "refund"}).json()["hits"]


def test_bad_input_is_rejected(client):
    assert client.post("/v1/chat", json={"question": ""}).status_code == 422
    assert client.post("/v1/chat", json={**TEAM, "session_id": "x"}).status_code == 422


def test_keys_admin_and_labs_switch():
    env = {"RAG_API_KEYS": "one,two", "RAG_ADMIN_KEY": "boss", "RAG__API__LABS_ENABLED": "false"}
    with TestClient(create_app(load_settings(env))) as c:
        assert c.post("/v1/chat", json=TEAM).status_code == 401
        wrong = {"Authorization": "Bearer nope"}
        assert c.post("/v1/chat", json=TEAM, headers=wrong).status_code == 401
        right = {"Authorization": "Bearer two"}
        assert c.post("/v1/chat", json=TEAM, headers=right).status_code == 200
        assert c.post("/v1/admin/ingest", headers=right).status_code == 401
        boss = {"Authorization": "Bearer boss"}
        assert c.post("/v1/admin/ingest", headers=boss).json()["unchanged"] == 8
        assert c.get("/v1/lab/documents", headers=right).status_code == 404


def test_rate_limit():
    with TestClient(create_app(load_settings({"RAG__API__RATE_LIMIT_PER_MINUTE": "2"}))) as c:
        codes = [c.post("/v1/chat", json=TEAM).status_code for _ in range(5)]
    assert codes.count(429) >= 1 and codes[0] == 200
