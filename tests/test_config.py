import pytest

from rag.config import load_settings

KEY = {"OPENAI_API_KEY": "test-key"}


def test_provider_follows_the_key():
    assert load_settings({}).offline
    online = load_settings(KEY)
    assert not online.offline
    assert online.models.embedding == "text-embedding-3-small"


def test_environment_overrides_yaml():
    s = load_settings({"RAG__RETRIEVAL__FINAL_K": "3", "RAG__GUARDRAILS__MODERATION": "false"})
    assert s.retrieval.final_k == 3
    assert s.guardrails.moderation is False


def test_typos_fail_at_startup():
    with pytest.raises(ValueError, match="final_q"):
        load_settings({"RAG__RETRIEVAL__FINAL_Q": "3"})


def test_production_needs_both_keys():
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        load_settings({"RAG_ENV": "production", "RAG_API_KEYS": "a"})
    with pytest.raises(ValueError, match="RAG_API_KEYS"):
        load_settings({"RAG_ENV": "production", **KEY})
    s = load_settings({"RAG_ENV": "production", "RAG_API_KEYS": "a,b", **KEY})
    assert s.guardrails.release_mode == "verify_then_release"
    assert "test-key" not in repr(s)


def test_fingerprint_changes_with_settings_that_change_answers():
    base = load_settings({}).answer_fingerprint()
    assert load_settings({"RAG__RETRIEVAL__FINAL_K": "3"}).answer_fingerprint() != base
    assert load_settings({"RAG__API__RATE_LIMIT_PER_MINUTE": "3"}).answer_fingerprint() == base
