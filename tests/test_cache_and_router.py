import pytest

from rag.cache.answers import same_intent
from rag.cache.kv import MemoryKV
from rag.config import load_settings
from rag.routing.router import Breaker, Router

S = load_settings({})


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        ("Price of the Team plan?", "How much is Team?", True),
        ("Price of the Team plan?", "Price of the Starter plan?", False),
        ("Is SMS supported?", "Is SMS not supported?", False),
        ("What is TS-4009?", "What is TS-2014?", False),
        ("Refund after 14 days?", "Refund after 30 days?", False),
    ],
)
def test_same_intent(a, b, same):
    assert same_intent(a, b, S.cache.contrast_terms)[0] is same


async def test_memory_kv_expires_evicts_and_counts():
    kv = MemoryKV(max_items=2)
    await kv.set("gone", b"1", -1)
    assert await kv.get("gone") is None
    for key in "abc":
        await kv.set(key, b"x", 60)
    assert await kv.get("a") is None and await kv.get("c") == b"x"
    assert [await kv.increment("n", 60) for _ in range(3)] == [1, 2, 3]


def test_router_sends_hard_questions_to_the_strong_model():
    router = Router(S.routing, S.models)
    assert router.route("What does Team cost?", 0.6, 1).tier == "fast"
    hard = "Compare Starter and Team, and which should I choose if I have 30 users?"
    assert router.route(hard, 0.6, 3).tier == "strong"


def test_breaker_opens_then_allows_one_trial():
    breaker = Breaker(failures=2, cooldown_s=0.0)
    breaker.record(False)
    assert breaker.available()
    breaker.cooldown_s = 60
    breaker.record(False)
    assert not breaker.available()
    breaker.cooldown_s = 0
    assert breaker.available()
    breaker.cooldown_s = 60
    assert not breaker.available()  # the trial is out, others wait
    breaker.record(True)
    assert breaker.available()
