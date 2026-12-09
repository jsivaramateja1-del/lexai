"""Transport robustness: every failure must fall back to quotes, never hang or traceback."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config, generator                                # noqa: E402


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests

            raise requests.HTTPError(f"{self.status_code} error")


def patch_post(monkeypatch, behaviour):
    """Replace requests.post inside generator with the given behaviour."""
    calls = {"n": 0}

    def fake_post(*args, **kwargs):
        calls["n"] += 1
        return behaviour(calls["n"], kwargs)

    monkeypatch.setattr(generator.requests, "post", fake_post)
    return calls


def ok_payload(text="A cited answer."):
    return {"choices": [{"message": {"content": text}}]}


def test_timeout_falls_back_with_an_error(monkeypatch):
    import requests

    def behaviour(n, kwargs):
        raise requests.Timeout("timed out")

    patch_post(monkeypatch, behaviour)
    reply = generator.call_llm([{"role": "user", "content": "hi"}])
    assert reply["text"] == ""
    assert "timed out" in reply["error"].lower()


def test_env_value_of_60_is_capped_to_30(monkeypatch):
    """A local .env must not be able to raise the ceiling above 30 s."""
    import importlib

    from src import config as config_module

    monkeypatch.setenv("LLM_TIMEOUT", "60")
    reloaded = importlib.reload(config_module)
    assert reloaded.LLM_TIMEOUT <= 30
    monkeypatch.delenv("LLM_TIMEOUT", raising=False)
    importlib.reload(config_module)


def test_budget_stops_a_retry(monkeypatch):
    """With no budget left, no further attempt is started."""
    calls = patch_post(monkeypatch, lambda n, kwargs: FakeResponse(429, text="rate limited"))
    reply = generator.call_llm([{"role": "user", "content": "hi"}], budget_s=0.0)
    assert reply["text"] == ""
    assert "budget" in reply["error"].lower()
    assert calls["n"] == 0, "no attempt should start once the budget is spent"


def test_timeout_is_at_most_thirty_seconds(monkeypatch):
    seen = {}

    def behaviour(n, kwargs):
        seen["timeout"] = kwargs.get("timeout")
        return FakeResponse(200, ok_payload())

    patch_post(monkeypatch, behaviour)
    generator.call_llm([{"role": "user", "content": "hi"}])
    read_timeout = seen["timeout"][1]
    assert read_timeout <= 30, f"read timeout is {read_timeout}s"


def test_one_retry_then_success(monkeypatch):
    def behaviour(n, kwargs):
        if n == 1:
            return FakeResponse(429, text="rate limited")
        return FakeResponse(200, ok_payload("Recovered answer."))

    calls = patch_post(monkeypatch, behaviour)
    reply = generator.call_llm([{"role": "user", "content": "hi"}])
    assert reply["text"] == "Recovered answer."
    assert calls["n"] == 2, "expected exactly one retry"


def test_401_is_reported_not_raised(monkeypatch):
    patch_post(monkeypatch, lambda n, kwargs: FakeResponse(401, text="unauthorised"))
    reply = generator.call_llm([{"role": "user", "content": "hi"}])
    assert reply["text"] == ""
    assert "401" in reply["error"]


def test_500_is_retried_then_reported(monkeypatch):
    calls = patch_post(monkeypatch, lambda n, kwargs: FakeResponse(500, text="server error"))
    reply = generator.call_llm([{"role": "user", "content": "hi"}])
    assert reply["text"] == ""
    assert "500" in reply["error"]
    assert calls["n"] == 2


def test_invalid_json_is_reported(monkeypatch):
    patch_post(monkeypatch, lambda n, kwargs: FakeResponse(200, ValueError("bad json")))
    reply = generator.call_llm([{"role": "user", "content": "hi"}])
    assert reply["text"] == ""
    assert reply["error"]


def test_empty_reply_is_reported(monkeypatch):
    patch_post(monkeypatch, lambda n, kwargs: FakeResponse(200, ok_payload("   ")))
    reply = generator.call_llm([{"role": "user", "content": "hi"}])
    assert reply["text"].strip() == ""


def test_pipeline_falls_back_to_quotes_on_empty_reply(monkeypatch):
    """An empty 200 must become mode llm_error with quoted passages, not an empty bubble."""
    from src import pipeline

    monkeypatch.setattr(config, "LLM_ENABLED", True, raising=False)
    monkeypatch.setattr(generator, "llm_available", lambda: True, raising=False)
    monkeypatch.setattr(generator, "build_messages", lambda *a, **k: [], raising=False)
    monkeypatch.setattr(generator, "call_llm",
                        lambda *a, **k: {"text": "  ", "latency_s": 0.1, "error": ""}, raising=False)
    monkeypatch.setattr(generator, "extractive_answer",
                        lambda question, hits: "Quoted passage text.", raising=False)
    monkeypatch.setattr(generator, "REFUSAL_MARKER", "do not cover", raising=False)
    from src import retriever as retriever_module

    monkeypatch.setattr(retriever_module, "search", lambda *a, **k: [
        {"chunk_id": "c", "text": "quoted", "source": "Patents_Act_1970.pdf", "page": 10,
         "score": 0.7, "distance": 0.3, "matched_by": "vector"},
    ], raising=False)

    result = pipeline.answer_question("can I patent software")
    assert result["mode"] == "llm_error"
    assert "Quoted passage text." in result["answer"]
    assert "Model unavailable" in result["answer"]
