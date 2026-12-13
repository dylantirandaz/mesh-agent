"""Four-provider protocol, accounting, retry, overflow, and cancellation conformance suite."""

from __future__ import annotations

import asyncio
import io
import json
import sys
import urllib.error
import urllib.request
from typing import Any

import pytest

from mesh_agent.agent import MeshAgent, _has_real_usage
from mesh_agent.llm import HTTPStatusError, ProxyLLM
from mesh_agent.tools import MESH_TOOL_DEFS, SUBAGENT_TOOL_DEFS


PROVIDERS: list[tuple[str, str, str]] = [
    ("openai", "gpt-6.2-astra", "http://proxy/openai/v1"),
    ("anthropic", "claude-opus-5-5", "http://proxy/anthropic"),
    ("openrouter", "moonshotai/kimi-k3.1-pro", "http://proxy/openrouter/v1"),
    ("google", "gemini-3-pro", "http://proxy/google/v1beta"),
]

RETRYABLE_STATUSES = [408, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529]
NON_RETRYABLE_STATUSES = [400, 401, 402, 403, 404, 422]


class _FakeHTTPResp:
    def __init__(self, payload: dict[str, Any] | bytes) -> None:
        self._raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")

    def __enter__(self) -> _FakeHTTPResp:
        return self

    def __exit__(self, *args: Any) -> bool:
        return False

    def read(self) -> bytes:
        return self._raw


def _make_llm(
    provider: str,
    model: str,
    base_url: str,
    *,
    effort: str | None = "high",
    max_retries: int = 3,
) -> ProxyLLM:
    cfg: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "baseUrl": base_url,
        "apiKey": "test-key",
    }
    if effort is not None:
        cfg["effort"] = effort
    return ProxyLLM(cfg, tools=MESH_TOOL_DEFS, max_retries=max_retries, retry_base_sec=0.0)


def _ok_payload(provider: str, text: str = "ok") -> dict[str, Any]:
    if provider == "openai":
        return {
            "status": "completed",
            "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}],
            "usage": {
                "input_tokens": 1000,
                "input_tokens_details": {"cached_tokens": 800},
                "output_tokens": 50,
                "output_tokens_details": {"reasoning_tokens": 20},
            },
        }
    if provider == "anthropic":
        return {
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 200,
                "cache_read_input_tokens": 800,
                "cache_creation_input_tokens": 100,
                "output_tokens": 50,
                "output_tokens_details": {"thinking_tokens": 20},
            },
        }
    if provider == "openrouter":
        return {
            "choices": [{"finish_reason": "stop", "message": {"content": text}}],
            "usage": {
                "prompt_tokens": 1100,
                "prompt_tokens_details": {"cached_tokens": 800, "cache_write_tokens": 100},
                "completion_tokens": 50,
                "completion_tokens_details": {"reasoning_tokens": 20},
                "cost": 0.0123,
            },
        }
    return {
        "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": text}]}}],
        "usageMetadata": {
            "promptTokenCount": 1000,
            "cachedContentTokenCount": 800,
            "candidatesTokenCount": 50,
            "thoughtsTokenCount": 20,
        },
    }


# ----- 1. Usage & cache accounting + runner.py:359/372 stdout contract ---------------------


@pytest.mark.parametrize("provider,model,base_url", PROVIDERS)
async def test_conformance_usage_and_cache_accounting_all_providers(monkeypatch, provider, model, base_url):
    calls = 0

    def fake_urlopen(req, timeout=None):
        nonlocal calls
        calls += 1
        return _FakeHTTPResp(_ok_payload(provider, "verified"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    llm = _make_llm(provider, model, base_url)
    resp = await llm.complete([{"role": "system", "text": "sys"}, {"role": "user", "text": "go"}])

    # Normal payloads without "choices" (OpenAI/Anthropic/Google) must NEVER falsely retry.
    assert calls == 1
    assert resp["text"] == "verified"
    assert resp["api_error"] is None
    u = resp["usage"]
    assert u["input"] == 200
    assert u["cacheRead"] == 800
    assert u["output"] == 50
    assert u["reasoning"] == 20
    if provider in ("anthropic", "openrouter"):
        assert u["cacheWrite"] == 100
    if provider == "openrouter":
        assert u["cost"] == {"total": 0.0123}
    else:
        assert "cost" not in u
    assert _has_real_usage(resp) is True


@pytest.mark.parametrize(
    "resp,expected",
    [
        ({"usage": {"input": 100, "cacheRead": 0, "output": 20}}, True),
        ({"usage": {"input": 0, "cacheRead": 0, "output": 0, "cost": {"total": 0.001}}}, True),
        ({"usage": {"input": 0, "cacheRead": 0, "output": 0}, "api_error": "upstream"}, False),
        ({"usage": {"input": 50, "cacheRead": 0, "output": 0}, "api_error": "upstream"}, False),
        ({"usage": {}, "api_error": "upstream"}, False),
        ({"usage": {"input": 0, "cacheRead": 0, "output": 0}}, False),
    ],
)
def test_conformance_has_real_usage_protects_runner_cost_usd(resp, expected):
    assert _has_real_usage(resp) is expected


async def test_conformance_depth1_stdout_never_emits_error_or_poisons_cost(tmp_path):
    class PoisonProbeLLM:
        def __init__(self) -> None:
            self.turn = 0

        def fork_subagent(self, tools):
            class Sub:
                async def complete(self, history):
                    return {
                        "text": None,
                        "reasoning": None,
                        "tool_calls": [],
                        "usage": {"input": 100, "cacheRead": 0, "output": 0},
                        "stop_reason": "error",
                        "truncated": False,
                        "api_error": "upstream timeout",
                    }

            return Sub()

        async def complete(self, history):
            self.turn += 1
            if self.turn == 1:
                return {
                    "text": None,
                    "reasoning": None,
                    "tool_calls": [{"id": "s1", "name": "subagent", "arguments": {"prompt": "inspect"}}],
                    "usage": {"input": 50, "cacheRead": 0, "output": 10, "cost": {"total": 0.002}},
                    "stop_reason": "tool_use",
                    "truncated": False,
                }
            return {
                "text": "done",
                "reasoning": None,
                "tool_calls": [],
                "usage": {"input": 60, "cacheRead": 40, "output": 8, "cost": {"total": 0.002}},
                "stop_reason": "end_turn",
                "truncated": False,
            }

    events: list[dict[str, Any]] = []
    agent = MeshAgent(llm=PoisonProbeLLM(), emit=events.append, session_dir=tmp_path / "sessions")
    assert await agent.run("task", asyncio.Event()) is True
    assert not any(e["type"] == "error" for e in events)
    msg_events = [e for e in events if e["type"] == "message"]
    assert len(msg_events) == 2
    assert all(isinstance(m["usage"].get("cost", {}).get("total"), float) for m in msg_events)


# ----- 2. Retryable HTTP codes vs non-retryable client/policy errors -----------------------


@pytest.mark.parametrize("status", RETRYABLE_STATUSES)
def test_conformance_retries_all_transient_http_codes(monkeypatch, status):
    attempts = 0

    def fake_urlopen(req, timeout=None):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise urllib.error.HTTPError(req.full_url, status, "transient", {}, io.BytesIO(b"retry me"))
        return _FakeHTTPResp({"ok": True})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    llm = _make_llm("openrouter", "moonshotai/kimi-k3.1-pro", "http://proxy/openrouter/v1", max_retries=2)
    assert llm._post("http://proxy/openrouter/v1/chat/completions", {}, {}) == {"ok": True}
    assert attempts == 2


@pytest.mark.parametrize("status", NON_RETRYABLE_STATUSES)
def test_conformance_never_retries_client_or_policy_http_errors(monkeypatch, status):
    attempts = 0

    def fake_urlopen(req, timeout=None):
        nonlocal attempts
        attempts += 1
        body = b'{"error": {"code": "cyber_policy", "message": "flagged for cybersecurity risk"}}'
        raise urllib.error.HTTPError(req.full_url, status, "client error", {}, io.BytesIO(body))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    llm = _make_llm("openai", "gpt-6.2-astra", "http://proxy/openai/v1", max_retries=4)
    with pytest.raises(HTTPStatusError) as exc_info:
        llm._post("http://proxy/openai/v1/responses", {}, {})
    assert exc_info.value.status == status
    assert attempts == 1


# ----- 3. Malformed / empty HTTP-200 payloads across all 4 providers -----------------------


@pytest.mark.parametrize(
    "transient_payload",
    [
        {"choices": []},
        {"error": {"code": 429, "message": "rate limited"}},
        {"error": {"code": "520", "message": "cloudflare edge"}},
        {"choices": [{"error": {"code": 502, "message": "bad gateway"}}]},
        {"error": {"message": "Upstream request timeout"}},
        {"type": "error", "error": {"type": "overloaded_error", "message": "overloaded"}},
        {"type": "error", "error": {"type": "rate_limit_error", "message": "rate limited"}},
        {"type": "error", "error": {"type": "api_error", "message": "internal error"}},
    ],
)
def test_conformance_retries_transient_http200_payloads(monkeypatch, transient_payload):
    attempts = 0

    def fake_urlopen(req, timeout=None):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return _FakeHTTPResp(transient_payload)
        return _FakeHTTPResp(_ok_payload("openrouter", "recovered"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    llm = _make_llm("openrouter", "moonshotai/kimi-k3.1-pro", "http://proxy/openrouter/v1", max_retries=2)
    out = llm._post("http://proxy/openrouter/v1/chat/completions", {}, {})
    assert attempts == 2
    assert out["choices"][0]["message"]["content"] == "recovered"


@pytest.mark.parametrize(
    "non_retryable_payload",
    [
        {"error": {"code": 400, "message": "bad request"}},
        {"error": {"code": "cyber_policy", "message": "flagged for possible cybersecurity risk"}},
        {"error": {"message": "content_filter policy violation"}},
        {"type": "error", "error": {"type": "invalid_request_error", "message": "invalid parameter"}},
        {"content": [], "stop_reason": "refusal", "usage": {}},
        {"promptFeedback": {"blockReason": "SAFETY"}, "candidates": []},
        {"status": "incomplete", "incomplete_details": {"reason": "content_filter"}, "output": []},
    ],
)
def test_conformance_never_retries_non_retryable_http200_errors_or_refusals(monkeypatch, non_retryable_payload):
    attempts = 0

    def fake_urlopen(req, timeout=None):
        nonlocal attempts
        attempts += 1
        return _FakeHTTPResp(non_retryable_payload)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    llm = _make_llm("openrouter", "moonshotai/kimi-k3.1-pro", "http://proxy/openrouter/v1", max_retries=4)
    out = llm._post("http://proxy/openrouter/v1/chat/completions", {}, {})
    assert attempts == 1
    assert out == non_retryable_payload


# ----- 4. Context-overflow detection across all 4 providers --------------------------------


@pytest.mark.parametrize(
    "status,body,expected",
    [
        (400, "This model's maximum context length is 200000 tokens", True),
        (400, "prompt is too long: 210000 tokens > 200000 maximum", True),
        (400, "The input token count (250000) exceeds the maximum number of tokens allowed", True),
        (400, "Range of input length should be [1, 129024]", True),
        (400, "Your request exceeded model token limit", True),
        (413, "request entity too large", True),
        (400, "This content was flagged for possible cybersecurity risk", False),
        (400, "invalid_request_error: bad schema", False),
        (400, "invalid parameter: input length must be positive integer", False),
    ],
)
def test_conformance_context_overflow_detection(status, body, expected):
    assert HTTPStatusError(status, body).is_context_overflow is expected


# ----- 5. Cancellation conformance across all 4 providers & forked subagents ---------------


@pytest.mark.parametrize("provider,model,base_url", PROVIDERS)
def test_conformance_cancel_propagates_to_forked_subagents_all_providers(provider, model, base_url):
    parent = _make_llm(provider, model, base_url)
    child = parent.fork_subagent(SUBAGENT_TOOL_DEFS)
    assert child.session_id != parent.session_id
    assert child._wait_retry(0.0) is False
    parent.cancel()
    assert parent._wait_retry(10.0) is True
    assert child._wait_retry(10.0) is True


async def test_conformance_stop_event_cancels_in_flight_bash_and_subagent(tmp_path, monkeypatch):
    real_exec = asyncio.create_subprocess_exec
    spawned = []

    async def py_exec(prog, flag, code, **kwargs):
        proc = await real_exec(sys.executable, "-u", "-c", code, **kwargs)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", py_exec)

    class HangLLM:
        def fork_subagent(self, tools):
            class Sub:
                async def complete(self, history):
                    return {
                        "text": None,
                        "reasoning": None,
                        "tool_calls": [{"id": "b1", "name": "bash", "arguments": {"command": "import time; time.sleep(30)", "timeout_s": 30}}],
                        "usage": {"input": 10, "cacheRead": 0, "output": 5},
                        "stop_reason": "tool_use",
                        "truncated": False,
                    }

            return Sub()

        async def complete(self, history):
            return {
                "text": None,
                "reasoning": None,
                "tool_calls": [{"id": "s1", "name": "subagent", "arguments": {"prompt": "wait"}}],
                "usage": {"input": 10, "cacheRead": 0, "output": 5},
                "stop_reason": "tool_use",
                "truncated": False,
            }

    stop = asyncio.Event()

    async def trigger():
        await asyncio.sleep(0.2)
        stop.set()

    stopper = asyncio.create_task(trigger())
    agent = MeshAgent(llm=HangLLM(), emit=lambda _: None, session_dir=tmp_path / "sessions")
    assert await asyncio.wait_for(agent.run("task", stop), timeout=3.0) is False
    await stopper
    assert len(spawned) == 1
    assert await asyncio.wait_for(spawned[0].wait(), timeout=2.0) != 0


# ----- 6. tool_choice="none" non-mutation & cache preservation across all 4 providers ------


@pytest.mark.parametrize("provider,model,base_url", PROVIDERS)
async def test_conformance_tool_choice_none_preserves_tools_and_never_mutates(monkeypatch, provider, model, base_url):
    sent: list[dict[str, Any]] = []

    def fake_post(self, url, headers, body):
        sent.append(body)
        return _ok_payload(provider, "summary")

    monkeypatch.setattr(ProxyLLM, "_post", fake_post)
    llm = _make_llm(provider, model, base_url, effort="high")
    resp = await llm.complete(
        [{"role": "system", "text": "sys"}, {"role": "user", "text": "wrap up"}],
        tool_choice="none",
    )
    assert resp["text"] == "summary"
    assert llm.effort == "high"
    assert llm.tools == MESH_TOOL_DEFS
    body = sent[0]
    assert len(body["tools"]) > 0
    if provider == "anthropic":
        assert body["tool_choice"] == {"type": "none"}
    elif provider == "google":
        assert body["toolConfig"] == {"functionCallingConfig": {"mode": "NONE"}}
    else:
        assert body["tool_choice"] == "none"
